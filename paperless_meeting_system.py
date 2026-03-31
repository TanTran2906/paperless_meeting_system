from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    T5Tokenizer, T5ForConditionalGeneration,
    pipeline
)
from pyannote.audio import Pipeline
import os
import json
import whisper
import torch
import soundfile as sf
import numpy as np
from datetime import timedelta
import re
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings("ignore")


"""
Workflow:
1. Khởi tạo hệ thống PaperlessMeetingSystem
2. Tải các mô hình AI cần thiết:
   - Whisper cho Speech-to-Text
   - PyAnnote cho Speaker Diarization
   - BART cho Text Summarization
   - Flan-T5 cho Key Moments Extraction
3. Xử lý cuộc họp:
    - Chuyển đổi âm thanh thành văn bản với timestamps
    self.whisper_model.transcribe(audio_path, word_timestamps=True)
    => Kết quả: danh sách các đoạn hội thoại kèm thời gian (start, end, text)
    - Phân biệt người nói sử dụng pyannote.audio
    self.diarization_pipeline(audio_path)
    => Kết quả: danh sách các đoạn với người nói (speaker, start, end, duration)
    
    - Kết hợp thông tin người nói và nội dung cuộc họp
    self.combine_speech_and_speakers(
        speech_result["segments"], speaker_segments)
    => Kết quả: danh sách các đoạn kết hợp (speaker, start, end, duration, text)
    => Tìm người nói tốt nhất cho mỗi đoạn bằng cách tính thời gian overlap giữa đoạn hội thoại và vùng người nói
    !!!Giải thích thêm tại sao phải cần kết hợp thông tin người nói và nội dung cuộc họp (Overlap)?
    Trong hệ thống, có hai nguồn dữ liệu độc lập:
        Whisper: Biết nội dung nói gì và nói vào lúc nào (ví dụ: 10.0s - 14.0s) nhưng không biết ai nói.
        PyAnnote: Biết ai đang nói vào lúc nào (ví dụ: Speaker A nói từ 8.0s - 11.0s),
        nhưng không biết nội dung là gì.

    Vấn đề: Thời gian của Whisper và PyAnnote thường không khớp nhau 100%,
    do cách xử lý tín hiệu của mỗi mô hình khác nhau.

    Giải pháp Overlap: Bằng cách tính toán xem đoạn văn bản của Whisper nằm đè lên phần thời gian của người nói nào nhiều nhất,
    chúng ta có thể suy luận ra chủ nhân của câu nói đó với độ chính xác cao nhất.
    
    Giải pháp khác: 
        WhisperX: làm được cả 2, tuy nhiên yêu cầu tài nguyên tính toán lớn hơn và cấu hình phức tạp hơn
        Sử dụng Embedding Giọng nói (Voice Embeddings):
            Cắt đoạn âm thanh tương ứng với câu nói của Whisper.
            Trích xuất "dấu vân tay giọng nói" (embedding) của đoạn đó.
            So sánh vector này với vector đặc trưng của các Speaker đã biết.
    
4. Tóm tắt nội dung cuộc họp sử dụng BART
    self.summarize_text(speech_result["full_text"])
    - Làm sạch văn bản, chia thành các đoạn nhỏ (≤ 900 ký tự)
    - Gửi từng đoạn vào BART để tóm tắt
    - Nếu kết quả dài > 800 ký tự, tóm tắt lại lần nữa
5. Trích xuất các key moments từ cuộc họp (task_assignment, decision, appointment, disagreement, action_item)
    self.extract_key_moments(combined_segments)
    - Sử dụng Flan-T5 để tạo mô tả chi tiết cho từng key moment
6. Phân tích người nói:
    self._analyze_speakers(combined_segments)
    => Kết quả: thống kê thời gian nói, số từ, số lần phát biểu cho từng người nói
7. Lưu kết quả vào file JSON và TXT
    self.save_results(result, output_dir)
    => Kết quả: file JSON chứa thông tin cuộc họp, tóm tắt, transcript chi tiết, key moments và phân tích người nói
"""


class PaperlessMeetingSystem:
    def __init__(self):
        """Khởi tạo hệ thống phòng họp không giấy"""
        self.setup_models()

    def setup_models(self):
        """Thiết lập các mô hình AI"""
        print("Đang tải các mô hình AI...")

        # 1. Whisper cho Speech-to-Text
        print("- Tải Whisper medium...")
        self.whisper_model = whisper.load_model("medium")

        # 2. PyAnnote cho Speaker Diarization
        print("- Tải pyannote.audio...")
        try:
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token="HUGGINGFACE_TOKEN"
            )
        except Exception as e:
            print(f"Lỗi tải pyannote: {e}")
            print("Sử dụng speaker diarization đơn giản...")
            self.diarization_pipeline = None

        # 3. BART cho Text Summarization
        print("- Tải BART large CNN...")
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=0 if torch.cuda.is_available() else -1
        )

        # 4. Flan-T5 cho Key Moments Extraction
        print("- Tải Flan-T5...")
        self.t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
        self.t5_model = T5ForConditionalGeneration.from_pretrained(
            "google/flan-t5-base")

        print("Hoàn thành tải mô hình!")

    def speech_to_text(self, audio_path: str) -> Dict[str, Any]:
        """Chuyển đổi âm thanh thành văn bản với timestamps"""
        print("Đang thực hiện Speech-to-Text...")

        # Sử dụng Whisper với timestamps
        result = self.whisper_model.transcribe(
            audio_path,
            word_timestamps=True,  # Lấy timestamps cho từng từ
            verbose=True  # Hiển thị tiến trình
        )
        """result format:
        {
            "text": 'Toàn bộ nội dung đã được chuyển thành văn bản',
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": "Hi everyone,",
                    "words": [
                        {"word": "Hi", "start": 0.0, "end": 0.5},
                        {"word": "everyone", "start": 0.5, "end": 1.0},
                    ]
                },
                ... 
            ],
            "language": "en"
        }
        """

        # Xử lý kết quả
        segments = []
        for segment in result["segments"]:
            segments.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip(),
                # "confidence": segment.get("avg_logprob", 0)
            })

        return {
            "full_text": result["text"],
            "segments": segments,
            "language": result["language"]
        }

    def speaker_diarization(self, audio_path: str) -> List[Dict[str, Any]]:
        """Phân biệt người nói"""
        print("Đang phân biệt người nói...")

        try:
            # Sử dụng pyannote.audio
            # Mô hình sẽ quét toàn bộ file âm thanh và trích xuất các vector đặc trưng của giọng nói để phân cụm chúng
            diarization = self.diarization_pipeline(audio_path)

            speakers = []
            # yield_label=True đảm bảo trả về thêm nhãn speaker(SPEAKER_00, SPEAKER_01,...) thay vì chỉ trả về thời gian và ID strack
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speakers.append({
                    "speaker": speaker,
                    "start": turn.start,
                    "end": turn.end,
                    "duration": turn.end - turn.start
                })

            return speakers

        except Exception as e:
            print(f"Lỗi speaker diarization: {e}")

    def combine_speech_and_speakers(self, speech_segments: List[Dict],
                                    speaker_segments: List[Dict]) -> List[Dict[str, Any]]:
        """Kết hợp thông tin speech-to-text và speaker diarization"""
        print("Đang kết hợp thông tin người nói và nội dung...")

        combined_segments = []
        # Duyệt qua từng đoạn hội thoại từ Whisper
        for speech_seg in speech_segments:
            # Lấy thông tin từ đoạn hội thoại
            speech_start = speech_seg["start"]
            speech_end = speech_seg["end"]
            speech_text = speech_seg["text"]

            # Tìm người nói tương ứng
            best_speaker = "UNKNOWN"  # Mặc định nếu không tìm thấy
            max_overlap = 0  # Vì Whisper không cung cấp thông tin người nói, cần xác định dựa trên độ chồng lấn thời gian với các đoạn người nói từ speaker_segments

            # Duyệt qua các đoạn người nói để tìm người nói phù hợp nhất
            """ 
            Whisper: speech_seg = { "start": 10.0, "end": 14.0 } (cung cấp văn bản theo thời gian, không có người nói)
            pyannote: speaker_segments = [
                { "start": 8.0,  "end": 11.0,  "speaker": "A" },
                { "start": 11.0, "end": 13.0,  "speaker": "B" },
                { "start": 13.0, "end": 16.0,  "speaker": "C" }
            ] (chia thời gian theo người nói, không có nội dung)
            ?? Đoạn 10.0 - 14.0 này thuộc về người nào nói
            Speaker A:
                start = 8.0, end = 11.0
                overlap_start = max(10.0, 8.0) = 10.0
                overlap_end = min(14.0, 11.0) = 11.0
                overlap_duration = 1.0
            Speaker B:
                start = 11.0, end = 13.0
                overlap_start = max(10.0, 11.0) = 11.0
                overlap_end = min(14.0, 13.0) = 13.0
                overlap_duration = 2.0
            Speaker C:
                start = 13.0, end = 16.0    
                overlap_start = max(10.0, 13.0) = 13.0
                overlap_end = min(14.0, 16.0) = 14.0
                overlap_duration = 1.0
            => Đoạn này có thời gian giao nhau lớn nhất với Speaker B (2.0 giây)
            speech_seg:       [---------10.0 ---- 14.0--------]
            speaker A:     [---8.0 --- 11.0---]          (1s overlap)
            speaker B:                 [--11.0 --13.0--]       (2s overlap) 
            speaker C:                          [--13.0--16.0--]    (1s overlap)
            """
            for speaker_seg in speaker_segments:
                speaker_start = speaker_seg["start"]
                speaker_end = speaker_seg["end"]

                # Tính toán khoảng thời gian giao nhau (overlap)
                # Nếu speech_seg và speaker_seg trùng thời gian càng nhiều => khả năng cao là cùng một người nói
                # Thời gian bắt đầu giao nhau
                overlap_start = max(speech_start, speaker_start)
                # Thời gian kết thúc giao nhau
                overlap_end = min(speech_end, speaker_end)
                # overlap_duration càng lớn =>  người nói phù hợp hơn
                overlap_duration = max(0, overlap_end - overlap_start)

                if overlap_duration > max_overlap:
                    max_overlap = overlap_duration
                    best_speaker = speaker_seg["speaker"]

            combined_segments.append({
                "speaker": best_speaker,
                "start": speech_start,
                "end": speech_end,
                "duration": speech_end - speech_start,
                "text": speech_text,
                # "confidence": speech_seg.get("confidence", 0)
            })

        return combined_segments

    def summarize_text(self, text: str) -> str:
        """Tóm tắt văn bản sử dụng BART với xử lý văn bản dài cải tiến"""
        print("Đang tóm tắt nội dung cuộc họp...")

        try:
            # Kiểm tra độ dài văn bản
            if len(text.strip()) < 100:
                return "Nội dung cuộc họp quá ngắn để tóm tắt."

            # Làm sạch văn bản
            text = self._clean_text_for_summary(text)

            # Chia văn bản thành các đoạn có nghĩa
            chunks = self._text_chunking(text, max_chunk_size=900)

            print(f"Chia văn bản thành {len(chunks)} đoạn để xử lý...")

            summaries = []
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) > 50:  # Chỉ tóm tắt nếu đủ dài
                    print(f"Đang xử lý đoạn {i+1}/{len(chunks)}...")

                    try:
                        # Tăng độ dài tóm tắt cho từng chunk
                        summary = self.summarizer(
                            chunk,
                            # Tính theo số token - 100 tokens ≈ 75 từ (english)
                            # Từ ngắn/phổ biến: Thường là 1 token (ex: approve, meeting)
                            # Từ dài/phức tạp: Có thể bị chia thành nhiều token (ví dụ: Paperless có thể thành Paper + less).
                            # Dấu câu và khoảng trắng: Cũng được tính là các token riêng biệt.

                            # Token giúp mô hình hiểu được gốc từ walking và walked => walk
                            # Vì mỗi mô hình có Context Window khác nhau (số token tối đa mà mô hình có thể xử lý trong một lần) nên mô hình dùng token chứ không phải từ
                            max_length=200,  # Giới hạn độ dài tối đa của bản tóm tắt cho mỗi đoạn
                            min_length=80,   # Đảm bảo bản tóm tắt không quá ngắn, giữ lại đủ thông tin quan trọng
                            do_sample=False,
                            truncation=True  # Tránh lỗi quá dài
                        )

                        if summary and len(summary) > 0:
                            summary_text = summary[0]["summary_text"].strip()
                            if summary_text:
                                summaries.append(summary_text)

                    except Exception as chunk_error:
                        print(f"Lỗi tóm tắt đoạn {i+1}: {chunk_error}")
                        # Thử với tham số đơn giản hơn
                        try:
                            simple_summary = self.summarizer(
                                chunk[:500],  # Cắt ngắn hơn
                                max_length=100,
                                min_length=30,
                                do_sample=False
                            )
                            if simple_summary and len(simple_summary) > 0:
                                summaries.append(
                                    simple_summary[0]["summary_text"].strip())
                        except:
                            continue

            if not summaries:
                return "Không thể tóm tắt nội dung cuộc họp do lỗi xử lý."

            # Kết hợp các tóm tắt
            combined_summary = " ".join(summaries)

            # Nếu kết quả vẫn quá dài, tóm tắt lại
            if len(combined_summary) > 800:
                print("Đang tóm tắt lần cuối...")
                try:
                    final_summary = self.summarizer(
                        combined_summary,
                        max_length=300,  # Tăng từ 200
                        min_length=150,  # Tăng từ 100
                        do_sample=False,
                        truncation=True
                    )[0]["summary_text"]
                    return final_summary
                except Exception as final_error:
                    print(f"Lỗi tóm tắt cuối: {final_error}")
                    # Trả về tóm tắt kết hợp nếu không thể tóm tắt lại
                    return combined_summary[:800] + "..."

            return combined_summary

        except Exception as e:
            print(f"Lỗi tóm tắt: {e}")

    def _clean_text_for_summary(self, text: str) -> str:
        """Làm sạch văn bản trước khi tóm tắt"""
        # Loại bỏ các ký tự đặc biệt và khoảng trắng thừa
        text = re.sub(r'\s+', ' ', text)  # Thay nhiều khoảng trắng bằng 1
        text = re.sub(r'[^\w\s\.,!?;:]', ' ', text)  # Giữ lại dấu câu cơ bản

        # Loại bỏ các từ lặp lại liên tiếp
        words = text.split()
        cleaned_words = []
        prev_word = ""

        for word in words:
            if word.lower() != prev_word.lower():
                cleaned_words.append(word)
            prev_word = word

        return " ".join(cleaned_words)

    def _text_chunking(self, text: str, max_chunk_size: int = 900) -> List[str]:
        """Chia văn bản theo câu và đoạn văn
        text: Chuỗi văn bản cần chia
        max_chunk_size: Kích thước tối đa của mỗi đoạn (mặc định 900 ký tự)
        => Trả về danh sách các đoạn văn bản nhỏ hơn hoặc bằng max_chunk_size
        """
        # Chia theo câu trước

        # Chia theo dấu chấm, chấm hỏi, chấm than
        sentences = re.split(r'[.!?]+', text)

        chunks = []
        current_chunk = ""
        # Duyệt qua từng câu
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Kiểm tra nếu thêm câu này vào chunk hiện tại có vượt quá giới hạn không
            if len(current_chunk) + len(sentence) + 1 > max_chunk_size:
                if current_chunk:  # Nếu current_chunk đang có nội dung => lưu vào danh sách, rồi bắt đầu đoạn mới
                    chunks.append(current_chunk.strip())
                    current_chunk = sentence
                else:
                    # Nếu sentence quá dài (hơn max_chunk_size) => cần chia nhỏ hơn theo từ
                    if len(sentence) > max_chunk_size:
                        words = sentence.split()  # Chia câu thành các từ
                        # Tạo một chunk tạm thời để chứa các từ
                        temp_chunk = ""
                        # Chia nhỏ câu thành các từ và thêm vào temp_chunk
                        for word in words:
                            # Kiểm tra nếu thêm từ này vào temp_chunk có vượt quá giới hạn không
                            if len(temp_chunk) + len(word) + 1 > max_chunk_size:
                                if temp_chunk:  # Nếu temp_chunk đã có nội dung => lưu vào danh sách
                                    chunks.append(temp_chunk.strip())
                                    temp_chunk = word
                            else:  # Nếu không vượt quá giới hạn, thêm từ vào temp_chunk
                                temp_chunk += " " + word if temp_chunk else word
                        if temp_chunk:
                            current_chunk = temp_chunk
                    else:
                        current_chunk = sentence
            else:  # Nếu không vượt quá giới hạn, thêm câu vào chunk hiện tại
                current_chunk += ". " + sentence if current_chunk else sentence
        # Kết thúc vòng lặp, nếu còn chunk nào chưa được thêm vào danh sách
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def extract_key_moments(self, combined_segments: List[Dict]) -> List[Dict[str, Any]]:
        """Trích xuất các key moments từ cuộc họp"""
        print("Đang trích xuất key moments...")

        key_moments = []

        # Từ khóa để nhận diện key moments
        keywords = {
            "task_assignment": ["assign", "task", "responsible", "do", "complete", "deadline"],
            "decision": ["decide", "decision", "agree", "approved", "final", "conclusion"],
            "appointment": ["meeting", "schedule", "appointment", "next", "date", "time"],
            "disagreement": ["disagree", "object", "against", "oppose", "concern", "issue"],
            "action_item": ["action", "follow up", "next step", "todo", "shall", "will"]
        }

        for segment in combined_segments:  # Duyệt qua từng đoạn hội thoại
            text = segment["text"].lower()
            # Kiểm tra xem đoạn hội thoại có chứa từ khóa của key moments không
            for moment_type, moment_keywords in keywords.items():
                # Nếu ít nhất 1 từ khóa xuất hiện trong text => coi như phát hiện moment
                if any(keyword in text for keyword in moment_keywords):

                    # Sử dụng Flan-T5 để tạo mô tả chi tiết
                    description = self._generate_moment_description(
                        segment["text"], moment_type)

                    key_moments.append({
                        "type": moment_type,
                        "speaker": segment["speaker"],
                        "start_time": self._format_time(segment["start"]),
                        "end_time": self._format_time(segment["end"]),
                        "original_text": segment["text"],
                        "description": description,
                        "timestamp": segment["start"]
                    })

        # Sắp xếp theo thời gian
        key_moments.sort(key=lambda x: x["timestamp"])

        return key_moments

    def _generate_moment_description(self, text: str, moment_type: str) -> str:
        """Tạo mô tả cho key moment sử dụng Flan-T5"""
        try:
            prompts = {
                "task_assignment": f"Summarize the task assignment in this text: {text}",
                "decision": f"What decision was made in this text: {text}",
                "appointment": f"What appointment or meeting was scheduled in this text: {text}",
                "disagreement": f"What disagreement or concern was raised in this text: {text}",
                "action_item": f"What action item was mentioned in this text: {text}"
            }
            # Nếu moment_type không nằm trong prompts, sẽ fallback về "Summarize this text: {text}"
            prompt = prompts.get(moment_type, f"Summarize this text: {text}")
            # return_tensors="pt": Chuyển văn bản thành dạng ma trận số (Tensors) để thư viện PyTorch có thể xử lý
            # max_length=512 & truncation=True: Đảm bảo câu lệnh không vượt quá giới hạn 512 token của mô hình T5. Nếu dài hơn, nó sẽ tự động cắt bỏ phần thừa.
            inputs = self.t5_tokenizer(
                prompt, return_tensors="pt", max_length=512, truncation=True)
            outputs = self.t5_model.generate(
                inputs.input_ids,
                max_length=100,
                num_beams=4,  # dùng beam search để chọn kết quả tốt nhất trong 4 kết quả sinh ra
                # Dừng việc tạo văn bản ngay khi AI đã hoàn thành câu (gặp dấu kết thúc), giúp tiết kiệm thời gian xử lý.
                early_stopping=True
            )
            # Sau khi mô hình trả về một dãy số (ID) - Pytorch xử lý
            # hàm này sẽ tra từ điển để chuyển ngược những con số đó thành chữ cái
            # skip_special_tokens=True: Loại bỏ các ký tự kỹ thuật của hệ thống (như <pad>, </s>)
            description = self.t5_tokenizer.decode(
                outputs[0], skip_special_tokens=True)
            return description

        except Exception as e:
            print(f"Lỗi tạo mô tả: {e}")
            return text

    def _format_time(self, seconds: float) -> str:
        """Định dạng thời gian"""
        return str(timedelta(seconds=int(seconds)))

    def process_meeting(self, audio_path: str, output_dir: str = "output_v6_test") -> Dict[str, Any]:
        """Xử lý toàn bộ cuộc họp"""
        print(f"Bắt đầu xử lý cuộc họp: {audio_path}")

        # Tạo thư mục output
        os.makedirs(output_dir, exist_ok=True)

        # 1. Speech to Text
        speech_result = self.speech_to_text(audio_path)

        # 2. Speaker Diarization
        speaker_segments = self.speaker_diarization(audio_path)

        # 3. Kết hợp Speech và Speaker
        combined_segments = self.combine_speech_and_speakers(
            speech_result["segments"],
            speaker_segments
        )

        # 4. Tóm tắt
        summary = self.summarize_text(speech_result["full_text"])

        # 5. Trích xuất Key Moments
        key_moments = self.extract_key_moments(combined_segments)

        # Chuẩn bị kết quả
        result = {
            "meeting_info": {
                "audio_file": audio_path,
                "language": speech_result.get("language", "en"),
                "total_duration": self._format_time(max([seg["end"] for seg in combined_segments])),
                "total_speakers": len(set([seg["speaker"] for seg in combined_segments]))
            },
            "full_transcript": speech_result["full_text"],
            "summary": summary,
            "detailed_transcript": combined_segments,
            "key_moments": key_moments,
            "speaker_analysis": self._analyze_speakers(combined_segments)
        }

        # Lưu kết quả
        self.save_results(result, output_dir)

        return result

    def _analyze_speakers(self, segments: List[Dict]) -> Dict[str, Any]:
        """Phân tích thông tin người nói"""
        speaker_stats = {}

        for segment in segments:
            speaker = segment["speaker"]
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    "total_time": 0,
                    "total_words": 0,
                    "segments_count": 0,
                    "topics": []
                }

            speaker_stats[speaker]["total_time"] += segment["duration"]
            speaker_stats[speaker]["total_words"] += len(
                segment["text"].split())
            speaker_stats[speaker]["segments_count"] += 1
            speaker_stats[speaker]["topics"].append(
                segment["text"][:100] + "...")

        return speaker_stats

    def save_results(self, result: Dict[str, Any], output_dir: str):
        """Lưu kết quả ra file"""
        print(f"Đang lưu kết quả vào thư mục: {output_dir}")

        # Lưu file JSON
        json_path = os.path.join(output_dir, "meeting_analysis.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        # Lưu file TXT
        txt_path = os.path.join(output_dir, "meeting_transcript.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("=== THÔNG TIN CUỘC HỌP ===\n")
            f.write(f"File âm thanh: {result['meeting_info']['audio_file']}\n")
            f.write(f"Ngôn ngữ: {result['meeting_info']['language']}\n")
            f.write(
                f"Thời lượng: {result['meeting_info']['total_duration']}\n")
            f.write(
                f"Số người tham gia: {result['meeting_info']['total_speakers']}\n\n")

            f.write("=== TÓM TẮT CUỘC HỌP ===\n")
            f.write(f"{result['summary']}\n\n")

            f.write("=== TRANSCRIPT CHI TIẾT ===\n")
            for segment in result['detailed_transcript']:
                f.write(
                    f"[{segment['start']:.1f}s - {segment['end']:.1f}s] {segment['speaker']}: {segment['text']}\n")

            f.write("\n=== KEY MOMENTS ===\n")
            for moment in result['key_moments']:
                f.write(
                    f"[{moment['start_time']}] {moment['type'].upper()} - {moment['speaker']}\n")
                f.write(f"Nội dung: {moment['original_text']}\n")
                f.write(f"Mô tả: {moment['description']}\n\n")

            f.write("=== PHÂN TÍCH NGƯỜI NÓI ===\n")
            for speaker, stats in result['speaker_analysis'].items():
                f.write(f"{speaker}:\n")
                f.write(f"  - Thời gian nói: {stats['total_time']:.1f}s\n")
                f.write(f"  - Số từ: {stats['total_words']}\n")
                f.write(f"  - Số lần phát biểu: {stats['segments_count']}\n\n")

        print(f"Đã lưu kết quả:")
        print(f"- JSON: {json_path}")
        print(f"- TXT: {txt_path}")

# Hàm main để chạy chương trình


def main():
    """Hàm chính để chạy hệ thống"""

    # Đường dẫn file âm thanh
    audio_file = "D:/Data_Store/Intern/CUSC/Code/paperless_meeting_system_en/ES2002d.Mix-Headset.wav"

    # Kiểm tra file tồn tại
    if not os.path.exists(audio_file):
        print(f"Không tìm thấy file âm thanh: {audio_file}")
        print("Vui lòng đảm bảo file ES2002d.Mix-Headset.wav có trong thư mục hiện tại")
        return

    try:
        # Khởi tạo hệ thống
        system = PaperlessMeetingSystem()

        # Xử lý cuộc họp
        result = system.process_meeting(audio_file)

        print("\n=== HOÀN THÀNH XỬ LÝ ===")
        print(f"Tóm tắt: {result['summary'][:200]}...")
        print(f"Số key moments: {len(result['key_moments'])}")
        print(f"Số người tham gia: {result['meeting_info']['total_speakers']}")

    except Exception as e:
        print(f"Lỗi xử lý: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
