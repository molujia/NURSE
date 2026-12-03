# OpenAI credentials

The statistical ranker and fixture provider run with the Python standard library. The OpenAI provider reads credentials on Linux and connects to the OpenAI HTTPS endpoint. For an interactive trial, use `--provider openai --prompt-key`. The terminal hides the key as you enter it.

For an unattended run, keep a UTF-8 JSON file outside the repository with an `apiKey` string. Pass its path with `--credential-json`. The Linux process reads the file before calling OpenAI. Keep the file accessible to the account running NURSE.

## SSH relay

If the remote machine has access to the dataset and the workstation has access to OpenAI, use the SSH relay. Install the repository on the remote machine and create a private `api-relay` directory inside it with mode `0700`. Pin the verified server key in the workstation's SSH known-hosts file.

```bash
python scripts/run_openai_trial.py --host runner.example.org --user runner \
  --remote-root /srv/NURSE --probe

python scripts/run_openai_trial.py --host runner.example.org --user runner \
  --remote-root /srv/NURSE --remote-dataset /srv/data/RE1-TT
```

The probe expects HTTP 401 without a key. The trial prompts for the key on the remote terminal. The workstation relay forwards to `api.openai.com:443`. The remote runner verifies the OpenAI TLS connection. Use `--remote-python` to select the remote interpreter and `--known-hosts` to select the verified host-key file.

To run or resume the expanded benchmark over the relay, supply the remote JSON credential and exclusion manifest paths.

```bash
python scripts/run_openai_trial.py --host runner.example.org --user runner \
  --remote-root /srv/NURSE --remote-dataset /srv/data/RE1-TT \
  --benchmark-run re1-openai --credential-json /srv/credentials/openai.json \
  --exclude-manifest /srv/NURSE/benchmarks/re1-tt-exclusions.json
```

## Host-bound credentials

Linux systems that provide an authorized `systemd-creds` setup can use `python -m nurse_stat_neural.credentials receive --output /path/to/credential.cred` to read a key from standard input and encrypt it. The parent directory must be private and owned by the runtime user. Use the encrypted output in `run` or `trial` with `--credential`. The optional `scripts/upload_key.py` supports hidden workstation entry to a host-verified receiver with an explicitly configured command path.
