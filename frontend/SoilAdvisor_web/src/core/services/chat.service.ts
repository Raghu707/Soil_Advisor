import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatResponse {
  answer: string;
  grounded: boolean;
  citations: ChatCitation[];
  intake_active: boolean;
  intake_stage: number;
  intake_answers: Record<string, string>;
  farm_profile: FarmProfile | null;
}

export interface FarmProfile {
  original_question: string;
  location: string;
  crop: string;
  land_size: string;
  goal: string;
  name: string;
}

export interface ChatCitation {
  document: string;
  page: number | null;
}

export interface TranscriptionResponse {
  transcript: string;
}

export interface AiServiceHealth {
  status: string;
  provider: string;
  model: string;
  llm_configured: boolean;
  transcription_configured: boolean;
  knowledge_base: {
    documents: number;
    chunks: number;
    semantic_indexed: boolean;
  };
}

@Injectable({
  providedIn: 'root'
})
export class ChatService {
  private readonly http = inject(HttpClient);

  checkHealth(): Observable<AiServiceHealth> {
    return this.http.get<AiServiceHealth>('/api/health');
  }

  sendMessage(
    messages: ChatMessage[],
    intakeStage = 0,
    intakeAnswers: Record<string, string> = {},
    farmProfile: FarmProfile | null = null
  ): Observable<ChatResponse> {
    return this.http.post<ChatResponse>('/api/chat', {
      messages,
      intake_stage: intakeStage,
      intake_answers: intakeAnswers,
      farm_profile: farmProfile
    });
  }

  transcribeAudio(audio: Blob): Observable<TranscriptionResponse> {
    const extension = audio.type.includes('mp4')
      ? 'm4a'
      : audio.type.includes('ogg')
        ? 'ogg'
        : audio.type.includes('wav')
          ? 'wav'
          : 'webm';
    const formData = new FormData();
    formData.append('file', audio, `voice-question.${extension}`);
    return this.http.post<TranscriptionResponse>('/api/transcribe', formData);
  }
}
