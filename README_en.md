# AI Highlight Clip · Find short clips in long recordings

[简体中文](./README.md)

Start with a shortlist when a course, interview, or livestream is too long to review manually. The app transcribes speech with timestamps, scores candidate moments against your topic and duration settings, and exports draft clips with subtitles and title ideas.

Public Python source. Running it uses Whisper, FFmpeg, and a model endpoint for scoring. The screenshots show the controls, logs, and an existing batch-processing example.

[Background](#context) · [Screenshots](#screenshots-and-demo) · [Workflow](#using-the-interface-and-workflow) · [Quick start](#quick-start) · [Contact](#contact)

## Context

Finding reusable moments in hours of video normally requires watching the full recording, noting timestamps, cutting clips, and recreating titles and subtitles. The process is time-consuming and editorial criteria can vary between reviewers.

AI Highlight Clip separates the initial review into observable stages while keeping keywords, target duration, and clip count configurable.

## Intended Users

- Course, interview, podcast, and live-content teams
- Operations teams processing large volumes of long-form video
- Developers studying AI-assisted video understanding and editing

## Example workflow

For an hour-long interview, ask for several short candidates around one topic. Review each clip in context before choosing which one to keep and how to title it.

## Screenshots and demo

<p align="center">
  <img src="./images/cover_tool.png" alt="Main interface" width="800"/>
  <br>
  <em>Main interface: configuration, task progress, and logs in one window.</em>
</p>
<p align="center">
  <img src="./images/cover_demo.png" alt="Batch processing example" width="800"/>
  <br>
  <em>Batch example: triaging a 30-episode 4K series (~44 GB of footage) into 30 topic-specific candidate highlight clips.</em>
</p>

## Capabilities

- **Timestamped transcription**: integrates OpenAI Whisper to transcribe speech into timestamped subtitle text, with multi-language support and a choice of model sizes to balance accuracy against hardware
- **Candidates from the subtitle timeline**: generate and score clips using the target duration, tolerance, and scan step
- **LLM content scoring**: a large language model reads the transcript in context and assigns a highlight score to each candidate segment, guided by user prompts and custom keywords
- **Candidate ranking**: segments are ranked on three signals — LLM score, keyword density, and content overlap — and the top N are selected with duplicates removed to avoid near-identical clips
- **Draft title generation (human-reviewed)**: produces a draft title for each selected clip as a starting point for editors; final titles are confirmed by a human before use
- **Subtitle layout optimization**: clips are cut and subtitles rendered with FFmpeg; a built-in line-breaking algorithm improves where subtitles wrap and how they read, with custom font support
- **Batch processing and desktop UI**: accepts a single file or an entire directory (a full course or series), shows progress and live logs in a PyQt5 interface, and opens the output folder in one click

## Using the interface and workflow

### Choose footage and selection criteria

Provide one authorized video or a folder of material. Choose a language and transcription model, then set the topic, target length, and number of candidates. Try a short sample before running a long batch.

### Transcription, candidates, and scoring

Whisper produces timestamped subtitles. The program builds subtitle windows using the target duration, tolerance, and step, then scores candidates using prompts and keywords. Highly overlapping clips are filtered. Review the candidates in their original context.

### Review exports and titles

FFmpeg renders the selected time ranges. Check whether each clip starts with enough context, ends cleanly, and spells names and numbers correctly. Review the suggested title against the actual clip before using it.

## Quick Start

### Requirements

- Python 3.8+
- FFmpeg available on `PATH` (a compatible Windows binary is included; on macOS/Linux see the [FFmpeg website](https://ffmpeg.org/download.html); verify with `ffmpeg -version`)
- A DashScope API key

### Installation & Launch

1. Clone the repository:

```bash
git clone https://github.com/toki-plus/ai-highlight-clip.git
cd ai-highlight-clip
```

2. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

> Note: installing `openai-whisper` may require a Rust build environment; see its official documentation if you run into issues.

4. Configure the API key: put your DashScope key in the `api_key` field of `config.ini`, or enter it in the application on first run. Never commit real credentials.

5. Run the application:

```bash
python yanqu_highlight_clip.py
```

Typical usage follows the interface top to bottom: configure the API key and recognition model → select a video file or directory → set clip count, target duration, highlight keywords, and subtitle options → start the job → review the candidates in `output_clips` and approve them manually.

## Workflow

```text
Long-form video
    -> Speech transcription
    -> Time-aligned transcript
    -> Sliding-window segmentation
    -> LLM-assisted scoring
    -> Candidate ranking and de-duplication
    -> FFmpeg clipping and subtitle rendering
    -> Human review and export
```

## Technical Design

- `LLMClient`: model calls and structured result handling; outputs are validated with Pydantic so scoring failures degrade safely
- `SubtitleService`: transcription and subtitle processing — Whisper transcription, timestamp alignment, and line-break optimization
- `AIPipeline`: orchestration of scoring, titling, and clipping, wiring together sliding-window segmentation, candidate ranking, and de-duplication
- `Processor`: media-file processing, wrapping FFmpeg clipping and subtitle rendering
- `MainWindow`: configuration, task state, and output management

Core technologies: Python, OpenAI Whisper, DashScope, Pydantic, FFmpeg, and PyQt5.

## Limitations

- Model scores are review suggestions, not replacements for editorial judgment; draft titles require human approval before use.
- Output quality depends on recording quality, language, model behavior, and prompts.
- Long videos require significant compute and disk resources.
- The current version does not include comprehensive automated tests or CI.

## 📂 More Projects

- [video-mover](https://github.com/toki-plus/video-mover) — Automated multi-platform content distribution pipeline: media processing, metadata generation, scheduling, platform adapters
- [ai-ttv-workflow](https://github.com/toki-plus/ai-ttv-workflow) — Desktop text-to-video workflow with human-in-the-loop checkpoints
- [ai-video-workflow](https://github.com/toki-plus/ai-video-workflow) — Multi-model AIGC video pipeline orchestrating image, video and music services
- [ai-mixed-cut](https://github.com/toki-plus/ai-mixed-cut) — Video re-creation workflow via structured asset library and script reassembly
- [ai-trader-for-mt4](https://github.com/toki-plus/ai-trader-for-mt4) — LLM×MT4 controlled-execution framework: constrained tools, risk rules, state management
- [ai-trader-for-mt5](https://github.com/toki-plus/ai-trader-for-mt5) — AI trading assistant and EA engineering framework for MetaTrader 5
- [auto-usps-tracker](https://github.com/toki-plus/auto-usps-tracker) — Batch shipment tracking and Excel reporting for cross-border e-commerce
- [AB-Video-Deduplicator](https://github.com/toki-plus/AB-Video-Deduplicator) — Experimental video re-creation tool based on high-frame-rate blending
- [netease-downloader](https://github.com/toki-plus/netease-downloader) — Netease Cloud Music desktop downloader: QR login, queue, ID3 tagging

## Contact

If you’re interested in this project, consider giving it a star. Your support encourages me to keep improving it.

If you’d like to learn more, share feedback, or discuss a collaboration, you can reach me through [my GitHub profile](https://github.com/toki-plus).

## License

See [LICENSE](./LICENSE).
