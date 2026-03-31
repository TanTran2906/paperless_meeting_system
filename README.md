# Paperless Meeting System 📋

Hệ thống xử lý và phân tích cuộc họp tự động bằng cách chuyển đổi âm thanh thành văn bản, phân biệt người nói, tóm tắt nội dung, và trích xuất những điểm quan trọng.

## Tính năng chính

- **Speech-to-Text**: Chuyển đổi âm thanh cuộc họp thành văn bản chi tiết với timestamps
    - Sử dụng mô hình **Whisper**
    - Hỗ trợ nhiều ngôn ngữ
    - Đầu ra có độ chính xác cao

- **Speaker Diarization**: Xác định ai đang nói
    - Sử dụng **PyAnnote Audio**
    - Tự động phân biệt từng người nói trong cuộc họp
    - Gán speaker labels cho mỗi đoạn hội thoại

- **Text Summarization**: Tóm tắt nội dung cuộc họp
    - Sử dụng mô hình **BART**
    - Giữ lại những thông tin quan trọng
    - Tóm tắt đa cấp (nếu cần)

- **Key Moments Extraction**: Trích xuất các điểm chính yếu
    - Sử dụng **Flan-T5**
    - Xác định: task assignments, decisions, appointments, disagreements, action items
    - Mô tả chi tiết cho từng key moment

- **Speaker Analysis**: Phân tích thống kê của từng người nói
    - Thời gian phát biểu
    - Số lượng từ
    - Số lần phát biểu

- **Output Structured**: Lưu kết quả dưới dạng JSON và TXT
    - Thông tin cuộc họp
    - Bản transcript đầy đủ
    - Tóm tắt nội dung
    - Key moments
    - Phân tích người nói

## Kiến trúc hệ thống

```
PaperlessMeetingSystem
├── setup_models()              # Tải các mô hình AI
├── transcribe_audio()          # Chuyển đổi âm thanh → văn bản
├── diarize_speakers()          # Phân biệt người nói
├── combine_speech_and_speakers()  # Kết hợp thông tin người nói
├── summarize_text()            # Tóm tắt văn bản
├── extract_key_moments()       # Trích xuất điểm chính
├── _analyze_speakers()         # Phân tích thống kê người nói
└── save_results()              # Lưu kết quả
```

## Yêu cầu hệ thống

### Dependencies

```
transformers       # Xử lý các mô hình AI
pyannote.audio     # Speaker diarization
openai-whisper     # Speech-to-text
torch              # Deep learning framework
soundfile          # Xử lý file âm thanh
numpy              # Tính toán số
```

### Hardware (Khuyến nghị)

- GPU NVIDIA (CUDA support) để tăng tốc độ xử lý
- RAM: Tối thiểu 8GB, khuyến nghị 16GB+
- Storage: Đủ dung lượng cho file âm thanh và mô hình AI (~10GB cho các mô hình)

## Cài đặt

1. **Clone repository**:

```bash
git clone <repository_url>
cd paperless_meeting_system
```

2. **Cài đặt dependencies**:

```bash
pip install -r requirements.txt
```

3. **Cấu hình Hugging Face Token** (cho PyAnnote):
    - Đăng ký tài khoản tại: https://huggingface.co
    - Lấy access token từ Settings > Access Tokens
    - Thay thế `HUGGINGFACE_TOKEN` trong code bằng token của riêng mình

## Sử dụng

### Cách đơn giản:

```python
from paperless_meeting_system import PaperlessMeetingSystem

# 1. Khởi tạo hệ thống
system = PaperlessMeetingSystem()

# 2. Xử lý tệp âm thanh
result = system.process_meeting(
    audio_path="path/to/meeting.wav",
    language="en"
)

# 3. Lưu kết quả
system.save_results(result, output_dir="./output")
```

### Output files:

**result.json**:

```json
{
  "meeting_info": {
    "audio_file": "...",
    "language": "en",
    "total_duration": "43:44",
    "total_speakers": 5
  },
  "full_transcript": "...",
  "summary": "...",
  "detailed_transcript": [...],
  "key_moments": [...],
  "speaker_analysis": {...}
}
```

**result.txt**:

- Bản transcript dễ đọc
- Tóm tắt cuộc họp
- Key moments
- Thống kê người nói

## Chi tiết quy trình xử lý

### 1. Speech-to-Text (Whisper)

- Chuyển đổi file âm thanh thành văn bản
- Lấy timestamp chính xác cho từng đoạn
- Output: `{"text": "...", "start": 2.66, "end": 4.64}`

### 2. Speaker Diarization (PyAnnote)

- Phân biệt giọng nói của từng người
- Xác định thời gian mỗi người nói
- Output: `{"speaker": "SPEAKER_00", "start": 2.66, "end": 4.64}`

### 3. Combining Information (Overlap Strategy)

- **Vấn đề**: Whisper và PyAnnote có timestamp không khớp nhau 100%
- **Giải pháp**: Tính toán overlap (thời gian chồng lấp) giữa đoạn văn bản và vùng người nói
- **Kết quả**: Gán speaker chính xác cho mỗi đoạn

### 4. Text Summarization (BART)

- Làm sạch văn bản, chia thành các đoạn nhỏ
- Tóm tắt từng đoạn với BART
- Nếu cần, tóm tắt lần thứ hai

### 5. Key Moments Extraction (Flan-T5)

- Phân loại các đoạn quan trọng (decisions, tasks, etc.)
- Tạo mô tả chi tiết bằng Flan-T5
- Output: `{"type": "decision", "description": "..."}`

### 6. Speaker Analytics

- Tính tổng thời gian nói
- Đếm số từ
- Đếm số lần phát biểu
- Tạo thống kê cho từng người nói

## Ví dụ output

### Meeting info

```
Audio File: ES2002d.Mix-Headset.wav
Language: en
Duration: 43:44
Speakers: 5
```

### Key moments

```
- Decision: Remove LCD display to reduce cost
- Action Item: Redraw prototype without LCD
- Task: Write final report with specifications
```

### Speaker stats

```
SPEAKER_00: 12:30 speaking time, 2,500 words, 45 turns
SPEAKER_01: 8:15 speaking time, 1,800 words, 32 turns
...
```

## Lưu ý quan trọng

1. **Hugging Face Token**: Bắt buộc cho PyAnnote speaker diarization
2. **File Format**: Hỗ trợ các format: WAV, MP3, FLAC
3. **Mô hình Size**:
    - Whisper Medium: ~1.4GB
    - PyAnnote: ~260MB
    - BART: ~1.6GB
    - Flan-T5: ~1.0GB
4. **Thời gian xử lý**: Tùy theo độ dài cuộc họp (thường 20-30% của độ dài file)

## Troubleshooting

### PyAnnote không tải được

```
Err: Lỗi tải pyannote
Solution:
1. Kiểm tra Hugging Face token
2. Cài đặt lại pyannote.audio
3. Sử dụng speaker diarization đơn giản (fallback mode)
```

### Out of memory

```
Solution:
1. Dùng Whisper base thay vì medium
2. Chia file âm thanh thành các đoạn nhỏ
3. Tăng RAM hoặc dùng GPU
```

### Timestamp không chính xác

```
Solution:
1. Kiểm tra quality của file âm thanh
2. Điều chỉnh overlap threshold
3. Sử dụng mô hình Whisper lớn hơn (large)
```
