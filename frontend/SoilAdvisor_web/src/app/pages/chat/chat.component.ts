import { CommonModule } from '@angular/common';
import {
  Component,
  ElementRef,
  OnInit,
  NgZone,
  OnDestroy,
  ViewChild,
  inject
} from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  ChatCitation,
  ChatMessage,
  ChatService,
  FarmProfile
} from '../../../core/services/chat.service';

interface Message extends ChatMessage {
  error?: boolean;
  grounded?: boolean;
  citations?: ChatCitation[];
  intakeQuestion?: boolean;
  intakeProgress?: number;
}

interface SpeechRecognitionResultLike {
  0: { transcript: string };
}

interface SpeechRecognitionEventLike {
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionErrorEventLike {
  error: string;
}

interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

interface SpeechWindow extends Window {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
}

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './chat.component.html'
})
export class ChatComponent implements OnInit, OnDestroy {
  @ViewChild('chatWindow') chatWindow?: ElementRef<HTMLElement>;

  private readonly chatService = inject(ChatService);
  private readonly ngZone = inject(NgZone);
  private mediaRecorder: MediaRecorder | null = null;
  private speechRecognition: SpeechRecognitionLike | null = null;
  private mediaStream: MediaStream | null = null;
  private audioChunks: Blob[] = [];
  private recordingTimer: ReturnType<typeof setInterval> | null = null;
  private recordingStartedAt = 0;
  private recordingPrefix = '';
  private liveTranscript = '';
  private intakeStage = 0;
  private intakeAnswers: Record<string, string> = {};
  private farmProfile: FarmProfile | null = null;

  readonly prompts = [
    'How can I improve my soil?',
    'What should I plant this season?',
    'My leaves are turning yellow'
  ];

  message = '';
  isRecording = false;
  isRequestingMicrophone = false;
  isTranscribing = false;
  isLoading = false;
  audioRecordingSupported = false;
  liveTranscriptionSupported = false;
  liveTranscriptionActive = false;
  serviceStatus: 'checking' | 'configured' | 'connected' | 'setup' | 'offline' =
    'checking';
  knowledgeSourceCount = 0;
  semanticIndexActive = false;
  recordingSeconds = 0;
  speechNotice = '';
  serviceNotice = '';

  messages: Message[] = [
    {
      role: 'assistant',
      content:
        'Hello! I’m your SoilAdvisor. Tell me what you’re growing and what’s happening in your field, and I’ll help you find a practical next step.\n\nYou can ask about soil health, crops, pests, irrigation, or fertilizer.'
    }
  ];

  constructor() {
    this.audioRecordingSupported =
      typeof window !== 'undefined' &&
      typeof MediaRecorder !== 'undefined' &&
      !!window.navigator.mediaDevices?.getUserMedia;
    if (typeof window !== 'undefined') {
      const speechWindow = window as SpeechWindow;
      this.liveTranscriptionSupported = !!(
        speechWindow.SpeechRecognition || speechWindow.webkitSpeechRecognition
      );
    }
  }

  ngOnInit(): void {
    this.refreshServiceStatus();
  }

  get serviceStatusText(): string {
    switch (this.serviceStatus) {
      case 'checking':
        return 'Checking AI service…';
      case 'configured':
        return this.knowledgeSourceCount
          ? `Gemini configured · ${this.knowledgeSourceCount} sources · ${this.retrievalModeText}`
          : 'Gemini configured · library empty';
      case 'connected':
        return this.knowledgeSourceCount
          ? `Gemini connected · ${this.knowledgeSourceCount} sources · ${this.retrievalModeText}`
          : 'Gemini connected · library empty';
      case 'setup':
        return 'AI setup needed';
      case 'offline':
        return 'AI service unavailable';
    }
  }

  private get retrievalModeText(): string {
    return this.semanticIndexActive ? 'hybrid search' : 'keyword search';
  }

  get recordingTime(): string {
    const minutes = Math.floor(this.recordingSeconds / 60)
      .toString()
      .padStart(2, '0');
    const seconds = (this.recordingSeconds % 60).toString().padStart(2, '0');
    return `${minutes}:${seconds}`;
  }

  ngOnDestroy(): void {
    this.stopRecordingTimer();
    this.stopLiveTranscription();
    if (this.mediaRecorder?.state === 'recording') {
      this.mediaRecorder.ondataavailable = null;
      this.mediaRecorder.onerror = null;
      this.mediaRecorder.onstop = null;
      this.mediaRecorder.stop();
    }
    this.mediaStream?.getTracks().forEach((track) => track.stop());
    this.mediaStream = null;
    this.mediaRecorder = null;
  }

  sendPrompt(prompt: string): void {
    this.message = prompt;
    this.send();
  }

  onMessageInput(event: Event): void {
    if (event.target instanceof HTMLTextAreaElement) {
      this.message = event.target.value;
    }
  }

  onEnter(event: Event): void {
    if (event instanceof KeyboardEvent && !event.shiftKey) {
      event.preventDefault();
      this.send();
    }
  }

  toggleVoiceInput(): void {
    if (this.isRecording) {
      this.stopRecording();
      return;
    }

    void this.startRecording();
  }

  async startRecording(): Promise<void> {
    if (
      !this.audioRecordingSupported ||
      typeof window === 'undefined' ||
      !window.navigator.mediaDevices
    ) {
      this.speechNotice =
        'Audio recording is not available in this browser. You can still type your question.';
      return;
    }

    const isLocalhost = ['localhost', '127.0.0.1', '::1'].includes(
      window.location.hostname
    );
    if (!window.isSecureContext && !isLocalhost) {
      this.speechNotice =
        'Microphone access requires a secure HTTPS connection. You can still type your question.';
      return;
    }

    this.speechNotice = '';
    this.isRequestingMicrophone = true;
    let stream: MediaStream | null = null;

    try {
      stream = await window.navigator.mediaDevices.getUserMedia({
        audio: true
      });
      const recorder = new MediaRecorder(stream);
      this.mediaStream = stream;
      this.mediaRecorder = recorder;
      this.recordingPrefix = this.message.trim();
      this.liveTranscript = '';
      this.audioChunks = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          this.audioChunks.push(event.data);
        }
      };
      recorder.onerror = () => {
        this.speechNotice =
          'The audio recording stopped unexpectedly. Please try again or type your question.';
        this.stopRecording();
      };
      recorder.onstop = () => {
        this.stopRecordingTimer();
        this.mediaStream?.getTracks().forEach((track) => track.stop());
        this.mediaStream = null;
        this.mediaRecorder = null;
        this.transcribeRecording(
          new Blob(this.audioChunks, {
            type: recorder.mimeType || this.audioChunks[0]?.type || 'audio/webm'
          })
        );
        this.audioChunks = [];
      };

      recorder.start();
      this.recordingStartedAt = Date.now();
      this.recordingSeconds = 0;
      this.isRecording = true;
      this.recordingTimer = setInterval(() => {
        this.recordingSeconds = Math.floor(
          (Date.now() - this.recordingStartedAt) / 1000
        );
      }, 1000);
      this.startLiveTranscription();
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
      this.mediaRecorder = null;
      const errorName = error instanceof DOMException ? error.name : '';
      this.speechNotice =
        errorName === 'NotAllowedError' || errorName === 'SecurityError'
          ? 'Microphone access is blocked. Allow microphone permission for this site, then try again.'
          : errorName === 'NotFoundError'
            ? 'No microphone was found. Connect a microphone or type your question.'
            : 'We couldn’t start recording. Check your microphone and try again.';
    } finally {
      this.isRequestingMicrophone = false;
    }
  }

  stopRecording(): void {
    const recorder = this.mediaRecorder;
    this.isRecording = false;
    this.stopRecordingTimer();
    this.stopLiveTranscription();

    if (!recorder || recorder.state !== 'recording') {
      this.mediaStream?.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
      return;
    }

    try {
      recorder.stop();
    } catch {
      this.mediaStream?.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
      this.mediaRecorder = null;
      this.audioChunks = [];
      this.speechNotice =
        'We couldn’t finish that recording. Please try again or type your question.';
    }
  }

  send(): void {
    const content = this.message.trim();
    if (!content || this.isLoading || this.isTranscribing) {
      return;
    }

    this.messages.push({ role: 'user', content });
    this.message = '';
    this.isLoading = true;
    this.serviceNotice = '';
    this.speechNotice = '';
    this.scrollToBottom();

    const conversation = this.messages
      .filter(({ error }) => !error)
      .slice(-12)
      .map(({ role, content: messageContent }) => ({
        role,
        content: messageContent
      }));

    this.chatService
      .sendMessage(
        conversation,
        this.intakeStage,
        this.intakeAnswers,
        this.farmProfile
      )
      .subscribe({
        next: ({
          answer,
          grounded,
          citations,
          intake_active: intakeActive,
          intake_stage: intakeStage,
          intake_answers: intakeAnswers,
          farm_profile: farmProfile
        }) => {
          this.intakeStage = intakeActive ? intakeStage : 0;
          this.intakeAnswers = intakeActive ? intakeAnswers : {};
          if (farmProfile) {
            this.farmProfile = farmProfile;
          }
          this.messages.push({
            role: 'assistant',
            content: answer,
            ...(intakeActive
              ? { intakeQuestion: true, intakeProgress: intakeStage }
              : { grounded, citations })
          });
          this.serviceStatus = 'connected';
          this.isLoading = false;
          this.scrollToBottom();
        },
        error: (error: { status?: number }) => {
          const notConfigured = error.status === 503;
          this.serviceStatus = notConfigured ? 'setup' : 'offline';
          this.serviceNotice = notConfigured
            ? 'Gemini is not configured. Set GEMINI_API_KEY in ai-service/.env and restart the AI service.'
            : 'The AI service could not answer. Check that it is running and that your Gemini key, model, and API quota are valid.';
          this.messages.push({
            role: 'assistant',
            content: notConfigured
              ? 'I can’t generate advice until Gemini is configured. Your question is still in this chat; set up the key and try again.'
              : 'I couldn’t get an answer from Gemini. Check the AI service connection and provider settings, then try again.',
            error: true
          });
          this.isLoading = false;
          this.scrollToBottom();
        }
      });
  }

  private refreshServiceStatus(): void {
    this.chatService.checkHealth().subscribe({
      next: ({ llm_configured, knowledge_base }) => {
        this.knowledgeSourceCount = knowledge_base.documents;
        this.semanticIndexActive = knowledge_base.semantic_indexed;
        this.serviceStatus = llm_configured ? 'configured' : 'setup';
      },
      error: () => {
        this.serviceStatus = 'offline';
      }
    });
  }

  private transcribeRecording(audio: Blob): void {
    if (audio.size === 0) {
      this.speechNotice =
        'No audio was captured. Tap the microphone and speak, then tap stop.';
      return;
    }

    if (this.liveTranscript) {
      this.message = [this.recordingPrefix, this.liveTranscript]
        .filter(Boolean)
        .join(' ');
      this.speechNotice =
        'Your words are in the message box. Review them, then tap send.';
      this.liveTranscript = '';
      this.recordingPrefix = '';
      return;
    }

    this.isTranscribing = true;
    this.speechNotice = 'Transcribing your voice note…';
    this.chatService.transcribeAudio(audio).subscribe({
      next: ({ transcript }) => {
        const text = transcript.trim();
        if (!text) {
          this.speechNotice =
            'We couldn’t hear any words in that recording. Try again or type your question.';
        } else {
          this.message = [this.recordingPrefix, text]
            .filter(Boolean)
            .join(' ');
          this.speechNotice =
            'Voice note transcribed. Review your message, then tap send.';
        }
        this.recordingPrefix = '';
        this.isTranscribing = false;
      },
      error: (error: { status?: number }) => {
        this.speechNotice =
          error.status === 503
            ? 'Voice transcription needs your provider key. Add it to ai-service/.env and restart the AI service.'
            : error.status === 413
              ? 'That voice note is too large. Please record a shorter question.'
              : 'We couldn’t transcribe that voice note. You can try again or type your question.';
        this.recordingPrefix = '';
        this.isTranscribing = false;
      }
    });
  }

  private startLiveTranscription(): void {
    if (!this.liveTranscriptionSupported || typeof window === 'undefined') {
      return;
    }

    const speechWindow = window as SpeechWindow;
    const SpeechRecognition =
      speechWindow.SpeechRecognition || speechWindow.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      this.liveTranscriptionSupported = false;
      return;
    }

    const recognition = new SpeechRecognition();
    this.speechRecognition = recognition;
    recognition.lang = window.navigator.language || 'en-US';
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onresult = (event) => {
      this.ngZone.run(() => {
        this.liveTranscript = Array.from(event.results)
          .map((result) => result[0]?.transcript ?? '')
          .join('')
          .trim();
        this.message = [this.recordingPrefix, this.liveTranscript]
          .filter(Boolean)
          .join(' ');
      });
    };
    recognition.onerror = (event) => {
      this.ngZone.run(() => {
        this.liveTranscriptionActive = false;
        this.speechNotice =
          event.error === 'not-allowed' || event.error === 'service-not-allowed'
            ? 'Allow microphone access for live text, or stop the recording to transcribe it afterward.'
            : 'Live text stopped. Your audio is still recording and can be transcribed when you stop.';
      });
    };
    recognition.onend = () => {
      this.ngZone.run(() => {
        this.liveTranscriptionActive = false;
        if (this.speechRecognition === recognition) {
          this.speechRecognition = null;
        }
      });
    };

    try {
      recognition.start();
      this.liveTranscriptionActive = true;
    } catch {
      this.speechRecognition = null;
      this.liveTranscriptionActive = false;
      this.speechNotice =
        'Live text could not start. Your audio will be transcribed when you stop recording.';
    }
  }

  private stopLiveTranscription(): void {
    const recognition = this.speechRecognition;
    if (!recognition) {
      this.liveTranscriptionActive = false;
      return;
    }

    try {
      recognition.stop();
    } catch {
      this.speechRecognition = null;
      this.liveTranscriptionActive = false;
    }
  }

  private stopRecordingTimer(): void {
    if (this.recordingTimer) {
      clearInterval(this.recordingTimer);
      this.recordingTimer = null;
    }
  }

  private scrollToBottom(): void {
    setTimeout(() => {
      const chatWindow = this.chatWindow?.nativeElement;
      if (chatWindow) {
        chatWindow.scrollTop = chatWindow.scrollHeight;
      }
    });
  }
}
