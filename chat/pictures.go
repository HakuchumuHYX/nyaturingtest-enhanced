package chat

import (
	"cmp"
	"fmt"
	"strings"
	"time"

	"autochat/plugins/nyaturingtest/llm"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/storage"
)

// waitPictures 等待本轮图片描述完成，最长 15 秒，超时后先用占位文本继续处理。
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

// describe 逐张下载并描述消息里的图片，回填占位标记，并按需把表情包收进图库。
func (s *Session) describe(m messages.Message) {
	defer close(m.CaptionDone)
	var direct, quoted int
	for _, pic := range m.Pictures {
		if s.ctx.Err() != nil {
			return
		}
		fallback := "[" + pic.Kind() + "]"
		image, reason, err := s.Images.ReadPicture(s.ctx, pic.URL, pic.Unique)
		if err != nil {
			s.Store.Warningf("处理群图片失败: %v", err)
			s.fillPicture(m, pic, cmp.Or(reason, fallback))
			continue
		}
		if pic.Sticker && !pic.Quoted {
			if err := s.Images.NoteSeen(image.Digest); err != nil {
				s.Store.Warningf("%v", err)
			}
		}
		if s.Role.Name == "" {
			s.fillPicture(m, pic, fallback)
			continue
		}
		if pic.Quoted {
			quoted++
			image.Input.Label = fmt.Sprintf("消息 %s 引用的第 %d 张图", m.ID, quoted)
		} else {
			direct++
			image.Input.Label = fmt.Sprintf("消息 %s 的第 %d 张图", m.ID, direct)
		}
		if !s.attachPicture(m, image.Input) {
			return
		}
		caption, keep, err := s.Images.Describe(s.ctx, s.ID, image, pic.Sticker)
		if err != nil {
			s.Store.Warningf("图片描述失败: %v", err)
			s.fillPicture(m, pic, fallback)
			continue
		}
		s.fillPicture(m, pic, "["+pic.Kind()+": "+caption+"]")
		if keep != nil && s.ctx.Err() == nil {
			s.spawn(func() {
				if err := s.Images.Collect(s.ctx, s.ID, image, *keep, pic.Quoted); err != nil {
					s.Store.Warningf("%v", err)
				}
			})
		}
	}
}

// 超时后消息可能已移入 history。只给仍在窗口内的原消息附图。
func (s *Session) attachPicture(m messages.Message, input llm.Image) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx.Err() != nil {
		return false
	}
	for _, batch := range s.messageBatches() {
		for _, item := range batch {
			if item.CaptionDone != m.CaptionDone || len(item.Pictures) == 0 {
				continue
			}
			if item.Time.After(s.state.Read) || s.recalled != nil {
				if s.originals == nil {
					s.originals = make(map[string][]llm.Image)
				}
				s.originals[m.ID] = append(s.originals[m.ID], input)
			}
			return true
		}
	}
	return false
}

func (s *Session) fillPicture(m messages.Message, pic messages.Picture, text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx.Err() != nil {
		return
	}
	for j, batch := range s.messageBatches() {
		for i := range batch {
			item := &batch[i]
			if item.CaptionDone != m.CaptionDone || !strings.Contains(item.Content, pic.Marker) {
				continue
			}
			item.ReplacePicture(pic, text)
			if j == 0 {
				if err := storage.SaveMessage(s.DB, s.ID, item.WithoutMarkers()); err != nil {
					s.Store.Warningf("%v", err)
				}
			}
			return
		}
	}
}
