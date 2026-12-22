package external

import (
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/webconsole"
)

var weatherCodes = map[int64]string{
	0: "晴", 1: "晴间多云", 2: "多云", 3: "阴", 45: "雾", 48: "雾",
	51: "毛毛雨", 53: "毛毛雨", 55: "毛毛雨", 56: "冻雨", 57: "冻雨",
	61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "冻雨",
	71: "小雪", 73: "中雪", 75: "大雪", 77: "小雪", 80: "阵雨", 81: "阵雨", 82: "强阵雨",
	85: "阵雪", 86: "阵雪", 95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "雷阵雨伴冰雹",
}

type forecast struct {
	data  gjson.Result
	until time.Time
}

var weatherCache sync.Map

// Weather 返回状态片段所在城市的当前天气和今明两天预报；缺少城市或查询失败返回空串。
func Weather(ctx context.Context, store *webconsole.Store, client *http.Client, segment gjson.Result) string {
	return WeatherOn(ctx, store, client, segment, "")
}

// WeatherOn 查询指定历史或未来日期（YYYY-MM-DD）的天气；day 为空时返回当前天气和今明预报。
func WeatherOn(ctx context.Context, store *webconsole.Store, client *http.Client, segment gjson.Result, day string) string {
	city := segment.Get("city").Str
	if city == "" {
		return ""
	}
	coords := fmt.Sprintf("latitude=%.1f&longitude=%.1f", segment.Get("lat").Float(), segment.Get("lon").Float())
	cached, ok := weatherCache.Load(coords)
	var data gjson.Result
	if ok && time.Now().Before(cached.(forecast).until) {
		data = cached.(forecast).data
	} else {
		ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		url := "https://api.open-meteo.com/v1/forecast?" + coords + "&current=temperature_2m,apparent_temperature,weather_code" +
			"&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max&timezone=auto&past_days=1&forecast_days=2"
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			store.Warningf("天气服务请求失败: %v", err)
			return ""
		}
		resp, err := client.Do(req)
		if err != nil {
			store.Warningf("天气服务请求失败: %v", err)
			return ""
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			store.Warningf("天气服务 HTTP %d", resp.StatusCode)
			return ""
		}
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			store.Warningf("天气服务请求失败: %v", err)
			return ""
		}
		if !gjson.ValidBytes(raw) {
			store.Warningf("天气服务响应不是合法 JSON")
			return ""
		}
		data = gjson.ParseBytes(raw)
		weatherCache.Store(coords, forecast{data, time.Now().Add(30 * time.Minute)})
	}
	daily := data.Get("daily")
	forecastFor := func(date string) string {
		for i, d := range daily.Get("time").Array() {
			if d.Str != date {
				continue
			}
			index := "." + strconv.Itoa(i)
			low, high, code := daily.Get("temperature_2m_min"+index), daily.Get("temperature_2m_max"+index), daily.Get("weather_code"+index)
			if low.Type != gjson.Number || high.Type != gjson.Number || code.Type != gjson.Number {
				if day != "" {
					store.Warningf("指定日期天气字段无效: %s", date)
				}
				break
			}
			text := fmt.Sprintf("%d～%d°C %s", roundTemp(low.Float()), roundTemp(high.Float()), weatherCodes[code.Int()])
			if rain := daily.Get("precipitation_probability_max" + index).Int(); rain > 0 {
				text += fmt.Sprintf("（降水概率 %d%%）", rain)
			}
			return text
		}
		return ""
	}
	if day != "" {
		if text := forecastFor(day); text != "" {
			return city + " " + text
		}
		return ""
	}
	current := data.Get("current")
	date, _, _ := strings.Cut(current.Get("time").Str, "T")
	today, err := time.Parse(time.DateOnly, date)
	temp, code, apparent := current.Get("temperature_2m"), current.Get("weather_code"), current.Get("apparent_temperature")
	if err != nil || temp.Type != gjson.Number || code.Type != gjson.Number || apparent.Type != gjson.Number {
		store.Warningf("实时天气日期或气温字段无效")
		return ""
	}
	first, next := forecastFor(date), forecastFor(today.AddDate(0, 0, 1).Format(time.DateOnly))
	if first == "" || next == "" {
		store.Warningf("天气预报缺少今天或明天的数据")
		return ""
	}
	return fmt.Sprintf("%s，现在 %d°C %s，体感 %d°C；今天 %s；明天 %s", city, roundTemp(temp.Float()), weatherCodes[code.Int()], roundTemp(apparent.Float()), first, next)
}

func roundTemp(v float64) int { return int(math.RoundToEven(v)) }
