package chat

import (
	"fmt"
	"log"
	"strings"
	"time"

	"hakubot-autochat/plugins/nyaturingtest/images"
	"hakubot-autochat/plugins/nyaturingtest/llm"
	"hakubot-autochat/plugins/nyaturingtest/messages"
	"hakubot-autochat/plugins/nyaturingtest/storage"
)

func (s *Session) waitPictures(batch []messages.Message) {
	timer := time.NewTimer(15 * time.Second)
	defer timer.Stop()
	for _, m := range batch {
		if m.CaptionDone == nil {
			continue
		}
		select {
		case <-s.ctx.Done():
			return
		case <-timer.C:
			s.Store.Warningf("图片等待超时，先处理占位")
			return
		case <-m.CaptionDone:
		}
	}
}

func (s *Session) describe(m messages.Message) {
	defer close(m.CaptionDone)
	var direct, quoted int
	for _, pic := range m.Pictures {
		data, err := s.Images.Fetch(s.ctx, pic.URL)
		if err != nil {
			s.Store.Warningf("处理群图片失败: %v", err)
			continue
		}
		input, ext, err := images.Prepare(data)
		if err != nil {
			s.Store.Warningf("处理群图片失败: %v", err)
			continue
		}
		label := "图片"
		if pic.Sticker {
			label = "表情包"
		}
		if pic.Quoted {
			quoted++
			input.Label = fmt.Sprintf("消息 %s 引用的第 %d 张图", m.ID, quoted)
		} else {
			direct++
			input.Label = fmt.Sprintf("消息 %s 的第 %d 张图", m.ID, direct)
		}
		s.mu.Lock()
		for _, item := range s.pending {
			if item.ID == m.ID && strings.Contains(item.Content, pic.Marker) {
				if s.originals == nil {
					s.originals = make(map[string][]llm.Image)
				}
				s.originals[m.ID] = append(s.originals[m.ID], input)
				break
			}
		}
		s.mu.Unlock()
		caption, err := s.Images.Describe(s.ctx, s.ID, data, input, ext, pic.Sticker)
		if err != nil {
			s.Store.Warningf("处理群图片失败: %v", err)
			continue
		}
		s.mu.Lock()
		for j, items := range [][]messages.Message{s.pending, s.history} {
			for k := range items {
				item := &items[k]
				if item.ID != m.ID || !strings.Contains(item.Content, pic.Marker) {
					continue
				}
				item.Content = strings.Replace(item.Content, pic.Marker, "["+label+": "+caption+"]", 1)
				if j == 1 {
					if err := storage.SaveMessage(s.DB, s.ID, *item); err != nil {
						log.Print(err)
					}
				}
			}
		}
		s.mu.Unlock()
	}
}
