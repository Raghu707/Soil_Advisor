import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting, HttpTestingController } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { ChatService } from './chat.service';

describe('ChatService', () => {
  let service: ChatService;
  let httpTestingController: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()]
    });
    service = TestBed.inject(ChatService);
    httpTestingController = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpTestingController.verify();
  });

  it('should be created', () => {
    expect(service).toBeTruthy();
  });

  it('sends the conversation to the same-origin chat API', () => {
    const messages = [{ role: 'user' as const, content: 'Is my soil too acidic?' }];

    service.sendMessage(messages).subscribe();

    const request = httpTestingController.expectOne('/api/chat');
    expect(request.request.method).toBe('POST');
    expect(request.request.body).toEqual({
      messages,
      intake_stage: 0,
      intake_answers: {},
      farm_profile: null
    });
    request.flush({
      answer: 'A soil test can confirm the pH. [1]',
      grounded: true,
      citations: [{ document: 'soil-guide.pdf', page: 2 }],
      intake_active: false,
      intake_stage: 0,
      intake_answers: {},
      farm_profile: null
    });
  });

  it('uploads voice recordings to the same-origin transcription API', () => {
    const audio = new Blob(['voice data'], { type: 'audio/webm' });

    service.transcribeAudio(audio).subscribe();

    const request = httpTestingController.expectOne('/api/transcribe');
    expect(request.request.method).toBe('POST');
    expect(request.request.body).toBeInstanceOf(FormData);
    const formData = request.request.body as FormData;
    expect(formData.get('file')).toBeInstanceOf(File);
    expect((formData.get('file') as File).name).toBe('voice-question.webm');
    request.flush({ transcript: 'My field is very dry.' });
  });
});
