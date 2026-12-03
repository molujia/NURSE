## ADDED Requirements

### Requirement: Transfer and use an expiring host-bound credential

The uploader SHALL require a verified SSH host identity and transfer the secret on standard input. The receiver SHALL store ciphertext with mode `0600` and authenticate its intended name and expiration through `systemd-creds`.

#### Scenario: Reject a missing or expired credential

- **WHEN** the host encryption runtime is unavailable or the credential expires
- **THEN** the client stops the model call with a sanitized error
- **AND** the uploader reports only status and expiration on success

### Requirement: Accept a single-run credential from the server terminal

The trial runner SHALL offer hidden input from the server terminal and keep the entered credential in that process. It SHALL enforce an eight-hour use limit and pass no secret through command arguments, environment variables, output, or result files.

#### Scenario: Use direct entry on a server without the encryption runtime

- **WHEN** the operator selects direct entry and the terminal supports hidden input
- **THEN** the runner accepts one credential for the OpenAI requests in that run without storing it
- **AND** the runner rejects entry without a suitable terminal or after expiration

### Requirement: Support a workstation relay limited to OpenAI

The launcher SHALL use a host-verified SSH session to expose the workstation route through a private server socket. The workstation relay SHALL connect only to `api.openai.com:443`. The server SHALL verify the OpenAI TLS certificate and hostname before supplying the run credential.

#### Scenario: Check the route before entering the key

- **WHEN** the operator selects a no-credential probe
- **THEN** the server reports the OpenAI HTTPS response status without prompting for or transmitting an API key

### Requirement: Read an existing server-local credential file

The runner SHALL accept an explicitly supplied server JSON file containing an `apiKey` string. The server process SHALL read the secret locally and use it only for the OpenAI request. The launcher SHALL transmit only the path over SSH.

#### Scenario: Run an unattended static trial

- **WHEN** the operator supplies a valid JSON credential file path for an OpenAI run
- **THEN** the run starts without a terminal prompt
- **AND** malformed or unreadable files fail with diagnostics that exclude credential content
