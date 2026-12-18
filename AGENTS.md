# AGENTS.md

## Project

- speech.cpp runs speech models in C++ on [ggml](https://github.com/ggml-org/ggml): on macOS with Metal, on Windows and
  Linux with Vulkan or the CPU alone, and in browsers as WebAssembly.
- It is a library with one C API, `include/speech.h`, for any program that speaks text, recognizes speech or detects it.
- Each model's official implementation is the reference: each stage of a port is checked against tensors it dumps.
- README.md and `docs/` are for users; what a developer needs is in the code, this file and `skills/`.

## Architecture

Code does not reach past its module for an operation that belongs to another one.

- `include/speech.h`: plain C, opaque handles and UTF-8 strings. Errors are statuses whose category says what failed. A
  change an existing caller notices raises `SPEECH_API_VERSION_MAJOR`, the shared library's SOVERSION. The first change
  of a release that adds a function, option or enum value raises `SPEECH_API_VERSION_MINOR`.
- `src/api/` implements the C API over `src/engines/engine.h`. Its table of families in `src/api/speech.cpp` gives each
  family's task, layout, engine and voice files. Adding a family is adding its line.
- `src/engines/<family>-engine.cpp`: one engine per family. It declares in one table the request options its family
  takes, with defaults and ranges read from the model file, and the setters and the model information read that table.
- `src/families/<family>/`: one architecture, whichever weights it is given, read from its model's one GGUF file. It
  knows nothing of the C API, the worker or the command line.
- `src/common/`: what two families use in the same role, moved there when a second family needs it.
- `tools/`: the `speech` executable, a subcommand each, with the worker (`tools/worker/`), the HTTP server
  (`tools/server/`) and the catalog of models (`tools/catalog/`). Every subcommand reaches the models only through the
  C API. The library never reaches the network.
- The worker speaks JSON Lines. Its stdout carries the protocol alone and every log goes to stderr. Every request gets
  exactly one terminal message. The version in `ready` rises when a caller such as ASIST must change to keep working.
- `checks/`: a check per ported stage, `checks/api/` through the shared library, `checks/smoke/` for each entry point,
  `checks/compare/` between builds. `measure/` measures and passes or fails nothing. Comparisons across runtimes go to
  speech-bench (github.com/nyosegawa/speech-bench).
- `reference/<model>/`: a uv environment that pins the official code, `pins.py`, `convert.py` and the dump scripts.

## Code

- C++17, with ggml as a git submodule (the branch `speech.cpp` of github.com/nyosegawa/ggml) and no other dependency
  but two vendored single headers, cpp-httplib and miniaudio, which only `speech` compiles. A defect of ggml is fixed in
  the fork with its cases, not avoided here (`ggml-fork` skill).
- The library owns what the C API returns; the header says for how long and which functions any thread may call.
- Add no fallback behavior. A missing key or tensor, an unknown layout, a text longer than the model takes, an audio
  format not understood or a device that does not start throws an `Error` of its kind (`src/common/error.h`) that names
  the input at fault. Every entry point passes the error's category on.
- Nothing is truncated or moved to another device behind the caller's back. The library checks its input before ggml
  sees it, so that no input aborts the process.
- Fix a defect where its cause is, in a form in which it cannot happen. When a fix is much larger than the defect or
  needs a choice only the user can make, stop and ask.
- Keep each fact in one place and derive the rest. Extract code or add an abstraction only for a coherent
  responsibility that two current implementations show. A file nearing 500 lines calls for a review of its parts.
- A path is a UTF-8 string: open it with `open_file()` (`src/common/utf8.h`) or `std::filesystem::u8path()`, never
  `fopen()` on Windows.
- Pin every download: a Hugging Face repository by revision, a git dependency by commit, Python packages by `uv.lock`.
- Never commit model weights, dumps or audio.
- The GGUF layout is this repository's own, one file per model with its codec. `convert.py` writes it and `layout.cpp`
  reads it, changed in the same commit. A change the previous reader cannot read raises `speech.layout` and brings the
  previous layout up in the family's upgrade function (`add-model` skill).

## Comments

- English, full sentences, present tense, on a line of their own above the code. Say only what the code cannot: a
  tensor's layout, a quirk and the failure it causes, a measured value with its condition and date, or why the simpler
  approach was rejected. No restated names, narrated steps, history or TODOs. Headers' declarations get `/** */`.
- A tool starts with a comment that says what it does and its usage.

## Checks

- The checks are the tests. A check runs a stage on the dump's inputs, prints the error against the dump (SNR, largest
  difference, argmax agreement) and fails when it is beyond what the stage's arithmetic explains.
- A failing check points to a defect, not to a change of wording, a name or a configured value.
- Build with `cmake -B build && cmake --build build -j`. Add or update the check of a stage whose behavior changes, and
  run it on the CPU in F32 and on the GPU before committing (`python3 checks/run.py <family> --devices cpu,gpu`), and
  on Vulkan where it runs on the GPU (`windows-check` skill). The `pull-request` skill lists the smoke scripts to run.

## Text

- The tools' output, README.md, `docs/` and this file are in English; other languages appear only as data.
  README.ja.md says what README.md says, and a pull request that changes one changes the other.
- An error message names what failed and what to do. Speed is RTFx, the seconds of audio over the seconds they took.

## Decisions

- `docs/adr/` keeps the decisions the code cannot show, one file each, named by what it decides. Before changing a
  behavior, read the records whose names cover it, and tell the user first if the change contradicts one.
- Before committing, ask whether the work settled a choice or turned an approach down for good; if so, the record goes
  into the same commit (`adr` skill). Nothing else names a record.

## Pull requests

- Never commit on main. Each pull request is one coherent unit. A commit message and a title are one English sentence
  in the imperative, without a prefix; the body says what changed, why, and how it was checked.
- The user merges with a squash once CI passes; an agent merges only when told to.
- A defect found during other work is fixed in the next pull request that touches its place, not left for later.
- A change to what a user does or sees updates its pages in the same pull request (`docs` skill).
- Converted files go to Hugging Face only with the user's approval. Releases and tags are never deleted or moved.

## Skills

`skills/` holds the steps for `add-model`, `adr`, `docs`, `ggml-fork`, `pull-request`, `release`, `speed-up` and
`windows-check`; `.claude/skills` and `.agents/skills` link to it. Use the skill a task matches.
