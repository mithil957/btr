---
name: view
description: Attach local images or PDFs (PNG, JPEG, GIF, WebP, PDF) for multimodal visual inspection on the next turn.
tags: [vision, image, screenshot, pdf, multimodal]
---

`view` validates local image or PDF files (up to 20 MiB), reports MIME type, pixel dimensions, and byte size, and attaches their bytes natively to the tool result so multimodal providers (such as `--provider gemini`) can visually inspect them on the very next turn.

## Usage

- `view <path> [<path2> ...] [--json]`
  Supported formats: PNG, JPEG, GIF, WebP, PDF.

## Examples

```bash
# Inspect a UI screenshot or chart
view screenshots/dashboard.png

# Inspect multiple images or a PDF document together
view diagram.webp report.pdf
```
