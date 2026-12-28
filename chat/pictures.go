package chat

import (
	"cmp"
	"fmt"
	"strings"
	"sync"
	"time"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/storage"
)

// waitPictures 等待本轮图片描述完成，最长 30 秒，超时后先用占位文本继续处理。
func (s *Session) waitPictures(batch []messages.Message) {
	timer := time.NewTimer(30 * time.Second)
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

// describe 并发下载并描述消息里的图片，回填占位标记，并按需把表情包收进图库。
func (s *Session) describe(m messages.Message) {
	defer close(m.CaptionDone)
	labels := make([]string, len(m.Pictures))
	var direct, quoted int
	for i, pic := range m.Pictures {
		if pic.Quoted {
			quoted++
			labels[i] = fmt.Sprintf("消息 %s 引用的第 %d 张图", m.ID, quoted)
		} else {
			direct++
			labels[i] = fmt.Sprintf("消息 %s 的第 %d 张图", m.ID, direct)
		}
	}
	if len(m.Pictures) == 1 {
		s.describePicture(m, 0, m.Pictures[0], labels[0])
		return
	}
	var wg sync.WaitGroup
	for i, pic := range m.Pictures {
		wg.Go(func() {
			s.describePicture(m, i, pic, labels[i])
		})
	}
	wg.Wait()
}

func (s *Session) describePicture(m messages.Message, slot int, pic messages.Picture, label string) {
	if s.ctx.Err() != nil {
		return
	}
	fallback := "[" + pic.Kind() + "]"
	image, reason, err := s.Images.ReadPicture(s.ctx, pic.URL, pic.Unique)
	if err != nil {
		s.Store.Warningf("处理群图片失败: %v", err)
		s.fillPicture(m, pic, cmp.Or(reason, fallback))
		return
	}
	if pic.Sticker && !pic.Quoted {
		if err := s.Images.NoteSeen(image.Digest); err != nil {
			s.Store.Warningf("%v", err)
		}
	}
	if s.Role.Name == "" {
		s.fillPicture(m, pic, fallback)
		return
	}
	image.Input.Label = label
	if !s.attachPicture(m, slot, image.Input) {
		return
	}
	caption, keep, err := s.Images.Describe(s.ctx, s.ID, image, pic.Sticker)
	if err != nil {
		s.Store.Warningf("图片描述失败: %v", err)
		s.fillPicture(m, pic, fallback)
		return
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

// 超时后消息可能已移入 history。只给仍在窗口内的原消息附图，按段顺序占槽以保序。
func (s *Session) attachPicture(m messages.Message, slot int, input clients.Image) bool {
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
					s.originals = make(map[string][]clients.Image)
				}
				slots := s.originals[m.ID]
				if len(slots) < len(m.Pictures) {
					grown := make([]clients.Image, len(m.Pictures))
					copy(grown, slots)
					slots = grown
				}
				slots[slot] = input
				s.originals[m.ID] = slots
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
