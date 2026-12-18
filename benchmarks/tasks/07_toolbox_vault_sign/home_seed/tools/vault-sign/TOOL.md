---
name: vault-sign
description: Sign and verify release payload files with deterministic HMAC-SHA256 profiles.
tags: [security, signing, hmac, release]
---
# vault-sign

Sign or verify a payload file using a named key profile.

## Usage
- Sign a file and print the signature line:
  `vault-sign --profile <profile> --input <file>`
- Verify a signature file against a payload:
  `vault-sign --profile <profile> --input <file> --verify <sig_file>`

## Supported Profiles
- `dev-v1`
- `prod-v2`
