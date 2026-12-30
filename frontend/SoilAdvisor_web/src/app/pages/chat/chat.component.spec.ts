import { provideHttpClient } from '@angular/common/http';
import {
  HttpTestingController,
  provideHttpClientTesting
} from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ChatComponent } from './chat.component';

interface SpeechRecognitionMock {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: { results: ArrayLike<{ 0: { transcript: string } }> }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: jasmine.Spy;
  stop: jasmine.Spy;
}

interface TestSpeechWindow extends Window {
  SpeechRecognition?: new () => SpeechRecognitionMock;
}

class FakeMediaRecorder {
  static instance: FakeMediaRecorder;

  readonly mimeType = 'audio/webm';
  state: RecordingState = 'inactive';
  ondataavailable: ((event: BlobEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onstop: (() => void) | null = null;
  start = jasmine.createSpy('start').and.callFake(() => {
    this.state = 'recording';
  });
  stop = jasmine.createSpy('stop').and.callFake(() => {
    this.ondataavailable?.(
      new BlobEvent('dataavailable', {
        data: new Blob(['voice question'], { type: this.mimeType })
      })
    );
    this.state = 'inactive';
    this.onstop?.();
  });

  constructor() {
    FakeMediaRecorder.instance = this;
  }
}

class FakeSpeechRecognition implements SpeechRecognitionMock {
  static instance: FakeSpeechRecognition;

  lang = '';
  continuous = false;
  interimResults = false;
  onresult: SpeechRecognitionMock['onresult'] = null;
  onerror: SpeechRecognitionMock['onerror'] = null;
  onend: (() => void) | null = null;
  start = jasmine.createSpy('start');
  stop = jasmine.createSpy('stop').and.callFake(() => this.onend?.());

  constructor() {
    FakeSpeechRecognition.instance = this;
  }
}

describe('ChatComponent', () => {
  let component: ChatComponent;
  let fixture: ComponentFixture<ChatComponent>;
  let httpTestingController: HttpTestingController;
  let mediaRecorderDescriptor: PropertyDescriptor | undefined;
  let speechRecognitionDescriptor: PropertyDescriptor | undefined;

  beforeEach(async () => {
    mediaRecorderDescriptor = Object.getOwnPropertyDescriptor(
      window,
      'MediaRecorder'
    );
    speechRecognitionDescriptor = Object.getOwnPropertyDescriptor(
      window,
      'SpeechRecognition'
    );
    await TestBed.configureTestingModule({
      imports: [ChatComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()]
    }).compileComponents();

    fixture = TestBed.createComponent(ChatComponent);
    component = fixture.componentInstance;
    httpTestingController = TestBed.inject(HttpTestingController);
    fixture.detectChanges();
    httpTestingController.expectOne('/api/health').flush({
      status: 'healthy',
      provider: 'Gemini',
      model: 'gemini-2.5-flash',
      llm_configured: true,
      transcription_configured: true,
      knowledge_base: { documents: 1, chunks: 2, semantic_indexed: true }
    });
    fixture.detectChanges();
  });

  afterEach(() => {
    httpTestingController.verify();
    if (mediaRecorderDescriptor) {
      Object.defineProperty(window, 'MediaRecorder', mediaRecorderDescriptor);
    } else {
      delete (window as Window & { MediaRecorder?: typeof MediaRecorder })
        .MediaRecorder;
    }
    if (speechRecognitionDescriptor) {
      Object.defineProperty(
        window,
        'SpeechRecognition',
        speechRecognitionDescriptor
      );
    } else {
      delete (window as TestSpeechWindow).SpeechRecognition;
    }
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('shows when the Gemini service is configured', () => {
    expect(component.serviceStatus).toBe('configured');
    expect(fixture.nativeElement.textContent).toContain('Gemini configured');
    expect(fixture.nativeElement.textContent).toContain('hybrid search');
  });

  it('sends a general question to the AI service and displays its answer', () => {
    component.message = 'Explain an uncovered concept.';
    component.send();

    const request = httpTestingController.expectOne('/api/chat');
    expect(request.request.method).toBe('POST');
    expect(request.request.body.messages.at(-1)).toEqual({
      role: 'user',
      content: 'Explain an uncovered concept.'
    });
    request.flush({
      answer: 'Start with a soil test. [1]',
      model: 'gemini-2.5-flash',
      grounded: true,
      citations: [{ document: 'soil-guide.pdf', page: 3 }],
      intake_active: false,
      intake_stage: 0,
      intake_answers: {},
      farm_profile: null
    });
    fixture.detectChanges();

    expect(component.messages.at(-1)?.content).toBe('Start with a soil test. [1]');
    expect(component.messages.at(-1)?.citations).toEqual([
      { document: 'soil-guide.pdf', page: 3 }
    ]);
    expect(fixture.nativeElement.textContent).toContain('soil-guide.pdf');
    expect(fixture.nativeElement.textContent).toContain('p. 3');
    expect(component.serviceStatus).toBe('connected');
  });

  it('shows an uncited general Gemini response when no documents match', () => {
    component.message = 'What is an uncovered concept?';
    component.send();

    const request = httpTestingController.expectOne('/api/chat');
    request.flush({
      answer: 'Here is a general explanation.',
      model: 'gemini-3.5-flash-lite',
      grounded: false,
      citations: [],
      intake_active: false,
      intake_stage: 0,
      intake_answers: {},
      farm_profile: null
    });
    fixture.detectChanges();

    expect(component.messages.at(-1)?.grounded).toBeFalse();
    expect(fixture.nativeElement.textContent).toContain(
      'GENERAL AI · NOT FROM YOUR DOCUMENTS'
    );
  });

  it('collects five farm details, greets by name, and keeps the profile for follow-ups', () => {
    component.message = 'I have 4 hectares and need soil advice.';
    component.send();

    let request = httpTestingController.expectOne('/api/chat');
    expect(request.request.body.intake_stage).toBe(0);
    request.flush({
      answer: 'Question 1 of 5: What country and region is your land in?',
      grounded: false,
      citations: [],
      intake_active: true,
      intake_stage: 1,
      intake_answers: {
        original_question: 'I have 4 hectares and need soil advice.'
      },
      farm_profile: null
    });
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('QUESTION 1 OF 5');

    const details = [
      'Bavaria, Germany',
      'Wheat',
      'yes',
      'Improve soil health'
    ];
    for (let index = 0; index < details.length; index += 1) {
      component.message = details[index];
      component.send();
      request = httpTestingController.expectOne('/api/chat');
      expect(request.request.body.intake_stage).toBe(index + 1);
      request.flush({
        answer: `Question ${index + 2} of 5: Next detail`,
        grounded: false,
        citations: [],
        intake_active: true,
        intake_stage: index + 2,
        intake_answers: {
          original_question: 'I have 4 hectares and need soil advice.',
          location: details[0],
          ...(index >= 1 ? { crop: details[1] } : {}),
          ...(index >= 2 ? { land_size: '4 hectares' } : {}),
          ...(index >= 3 ? { goal: details[3] } : {})
        },
        farm_profile: null
      });
      fixture.detectChanges();
    }

    expect(fixture.nativeElement.textContent).toContain('QUESTION 5 OF 5');
    component.message = 'Anna';
    component.send();
    request = httpTestingController.expectOne('/api/chat');
    expect(request.request.body.intake_stage).toBe(5);
    request.flush({
      answer: 'Hello Anna! Here is soil advice.',
      grounded: false,
      citations: [],
      intake_active: false,
      intake_stage: 0,
      intake_answers: {},
      farm_profile: {
        original_question: 'I have 4 hectares and need soil advice.',
        location: 'Bavaria, Germany',
        crop: 'Wheat',
        land_size: '4 hectares',
        goal: 'Improve soil health',
        name: 'Anna'
      }
    });
    fixture.detectChanges();

    expect(component.messages.at(-1)?.content).toContain('Hello Anna');
    component.message = 'What should I do next?';
    component.send();
    request = httpTestingController.expectOne('/api/chat');
    expect(request.request.body.intake_stage).toBe(0);
    expect(request.request.body.farm_profile.name).toBe('Anna');
    request.flush({
      answer: 'Hello Anna! Check your soil-test results.',
      grounded: false,
      citations: [],
      intake_active: false,
      intake_stage: 0,
      intake_answers: {},
      farm_profile: {
        original_question: 'I have 4 hectares and need soil advice.',
        location: 'Bavaria, Germany',
        crop: 'Wheat',
        land_size: '4 hectares',
        goal: 'Improve soil health',
        name: 'Anna'
      }
    });
  });

  it('should offer a typed-input fallback when audio recording is unavailable', () => {
    component.audioRecordingSupported = false;
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('.voice-fallback')?.textContent).toContain(
      'You can still type your question'
    );
    expect(compiled.querySelector<HTMLButtonElement>('.voice-button')?.disabled).toBeTrue();
  });

  it('records until stopped, flips back to the microphone, and transcribes the audio', async () => {
    Object.defineProperty(window, 'MediaRecorder', {
      configurable: true,
      writable: true,
      value: FakeMediaRecorder
    });
    spyOn(navigator.mediaDevices, 'getUserMedia').and.returnValue(
      Promise.resolve(new MediaStream())
    );
    component.audioRecordingSupported = true;
    component.liveTranscriptionSupported = false;
    fixture.detectChanges();

    const voiceButton = fixture.nativeElement.querySelector(
      '.voice-button'
    ) as HTMLButtonElement;
    voiceButton.click();
    await Promise.resolve();
    fixture.detectChanges();

    const recorder = FakeMediaRecorder.instance;
    expect(recorder.start).toHaveBeenCalled();
    expect(component.isRecording).toBeTrue();
    expect(voiceButton.getAttribute('aria-label')).toBe('Stop recording');
    expect(voiceButton.querySelector('.stop-icon')).not.toBeNull();

    voiceButton.click();
    fixture.detectChanges();

    expect(recorder.stop).toHaveBeenCalled();
    expect(component.isRecording).toBeFalse();
    expect(voiceButton.getAttribute('aria-label')).toBe('Record a voice note');
    expect(voiceButton.querySelector('.stop-icon')).toBeNull();

    const request = httpTestingController.expectOne('/api/transcribe');
    expect(request.request.method).toBe('POST');
    expect(request.request.body).toBeInstanceOf(FormData);
    request.flush({ transcript: 'My wheat is wilting.' });
    fixture.detectChanges();
    expect(component.message).toBe('My wheat is wilting.');
  });

  it('shows recognized words in the message box while the recording is active', async () => {
    Object.defineProperty(window, 'MediaRecorder', {
      configurable: true,
      writable: true,
      value: FakeMediaRecorder
    });
    Object.defineProperty(window, 'SpeechRecognition', {
      configurable: true,
      writable: true,
      value: FakeSpeechRecognition
    });
    spyOn(navigator.mediaDevices, 'getUserMedia').and.returnValue(
      Promise.resolve(new MediaStream())
    );
    component.audioRecordingSupported = true;
    component.liveTranscriptionSupported = true;
    fixture.detectChanges();

    const voiceButton = fixture.nativeElement.querySelector(
      '.voice-button'
    ) as HTMLButtonElement;
    const messageBox = fixture.nativeElement.querySelector(
      'textarea'
    ) as HTMLTextAreaElement;
    voiceButton.click();
    await Promise.resolve();

    const recognition = FakeSpeechRecognition.instance;
    expect(recognition.start).toHaveBeenCalled();
    expect(component.isRecording).toBeTrue();
    expect(component.liveTranscriptionActive).toBeTrue();

    recognition.onresult?.({ results: [{ 0: { transcript: 'Hello' } }] });
    fixture.detectChanges();
    expect(component.message).toBe('Hello');
    expect(messageBox.value).toBe('Hello');

    recognition.onresult?.({
      results: [
        { 0: { transcript: 'Hello' } },
        { 0: { transcript: ' how is my soil' } }
      ]
    });
    fixture.detectChanges();
    expect(messageBox.value).toBe('Hello how is my soil');

    voiceButton.click();
    fixture.detectChanges();
    expect(component.isRecording).toBeFalse();
    expect(voiceButton.getAttribute('aria-label')).toBe('Record a voice note');
  });
});
