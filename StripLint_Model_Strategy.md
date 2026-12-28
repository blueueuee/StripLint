# StripLint — Gemini 4 Sprints Model Strategy

## Antigravity models

| Model | Best use | Thinking level |
|---|---|---|
| Gemini 4 Carbon | Complex algorithms, architecture, difficult bugs | High |
| Gemini 4 Neon | Backend development, integration, complex coding | High |
| Gemini Helium | Rapid implementation, frontend iterations, testing | Medium |
| Gemini 4 Hydrogen | Boilerplate, documentation, simple fixes | Medium |
| Claude Opus 5.5 | Independent code review, critical debugging | Thinking |

## Team allocation

### Shanmukh — Core algorithms
**Primary: Gemini 4 Carbon**
- Fragmentation simulation
- Geometric algorithms
- Information survivability scoring
- Layout optimization
- Edge-case analysis

**Secondary:** Gemini 4 Neon for implementation and Helium for unit tests.

### Kesav — Frontend and integration
**Primary: Gemini 4 Neon**
- React frontend
- Interactive blister-strip visualization
- 3D elements and animations
- Backend integration
- Deployment

**Secondary:** Helium for rapid UI changes and styling.

### Pratham — AI and computer vision
**Primary: Gemini 4 Neon**
- Multimodal extraction
- Prompt engineering
- Structured JSON outputs
- OpenCV image processing
- Bounding-box validation

**Secondary:** Carbon for difficult extraction and computer vision bugs.

## Models inside StripLint

| Purpose | API model ID |
|---|---|
| First-pass extraction | gemini-helium |
| Difficult or ambiguous extraction | gemini-4-neon |
| Report explanations | gemini-helium |

```mermaid
flowchart TD
    A[Blister strip image] --> B[Gemini Helium extraction]
    B --> C[Validation layer]
    C -->|Passed| D[Python fragmentation and scoring]
    C -->|Failed| E[Gemini 4 Neon re-extraction]
    E --> F[Revalidate]
    F -->|Passed| D
    F -->|Failed| G[Manual review]
```

Benchmark both extraction models on real strips before deciding on the default.

**Do not use an LLM for fragmentation simulation or survivability scoring.** Use deterministic Python algorithms.

## Recommended Antigravity configuration

If available, use Orchestrator mode:
- **Planner:** Gemini 4 Neon
- **Executor:** Gemini Helium

## Frictionless Pro account

Google AI Pro access and Gemini API quotas are separate. Check the event-provided API key, model availability, rate limits, and Cloud credits.

## Suggested development split

- **20%:** Carbon — hard problems.
- **50%:** Neon — serious implementation.
- **30%:** Helium — quick iteration.

Prioritize a working end-to-end prototype before refinements.

## References

- [Antigravity model documentation](https://antigravity.google/docs/models/)
- [Gemini Helium in Antigravity](https://antigravity.google/blog/gemini-helium-in-google-antigravity/)
- [Gemini 4 Neon in Antigravity](https://antigravity.google/blog/gemini-4-neon-in-google-antigravity/)
- [Google AI Studio — Gemini 4 Neon](https://aistudio.google.com/models/neon)
- [Gemini Helium developer guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-helium)
