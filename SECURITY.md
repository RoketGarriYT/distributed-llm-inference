# Security scope

Experimental local inference service, not a production multi-tenant API.
Use trusted checkpoints and tokenizer assets; malicious inputs have not been
exhaustively fuzzed. Bind to loopback, do not expose the plain HTTP listener
to the internet, use a private environment variable for bearer secrets,
and never commit model credentials or private logs. The API returns model
tool-call requests but does not execute them. Review all client-side tool
permissions independently. Report reproducible issues without secrets.
