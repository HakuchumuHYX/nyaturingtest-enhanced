package external

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/tidwall/gjson"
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

func Weather(ctx context.Context, client *http.Client, segment gjson.Result) string {
	return WeatherOn(ctx, client, segment, "")
}

func WeatherOn(ctx context.Context, client *http.Client, segment gjson.Result, day string) string {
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
			log.Print(err)
			return ""
		}
		resp, err := client.Do(req)
		if err != nil {
			log.Print(err)
			return ""
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			log.Printf("天气服务 HTTP %d", resp.StatusCode)
			return ""
		}
		var raw json.RawMessage
		if err := json.NewDecoder(resp.Body).Decode(&raw); err != nil {
			log.Print(err)
			return ""
		}
		data = gjson.ParseBytes(raw)
		weatherCache.Store(coords, forecast{data, time.Now().Add(30 * time.Minute)})
	}
	daily := func(index string) string {
		d := data.Get("daily")
		text := fmt.Sprintf("%.0f～%.0f°C %s", d.Get("temperature_2m_min."+index).Float(), d.Get("temperature_2m_max."+index).Float(), weatherCodes[d.Get("weather_code."+index).Int()])
		if rain := d.Get("precipitation_probability_max." + index).Int(); rain > 0 {
			text += fmt.Sprintf("（降水概率 %d%%）", rain)
		}
		return text
	}
	if day != "" {
		for i, date := range data.Get("daily.time").Array() {
			if date.Str == day {
				return city + " " + daily(strconv.Itoa(i))
			}
		}
		return ""
	}
	current := data.Get("current")
	return fmt.Sprintf("%s，现在 %.0f°C %s，体感 %.0f°C；今天 %s；明天 %s", city, current.Get("temperature_2m").Float(),
		weatherCodes[current.Get("weather_code").Int()], current.Get("apparent_temperature").Float(), daily("1"), daily("2"))
}
