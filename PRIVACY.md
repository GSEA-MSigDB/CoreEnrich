# CoreEnrich privacy and data transmission

CoreEnrich can operate without transmitting scientific input data. Whether
scientific identifiers leave the computer is controlled by Gene info and
model selection. Gene info defaults to `full`. Credential remembrance is
optional and off by default.

## Scientific-data services

When the corresponding option is selected, CoreEnrich sends:

- **MyGene.info** — gene identifiers, and the resolved organism taxonomy id
  unless Organism is `other`, when Gene info is `full` or `short`. Choose
  `none` to keep identifiers local.
- **OpenAI** — analysis prompts containing relevant gene identifiers, gene
  descriptions, gene-set or cluster names, phenotype labels, and prior model
  output needed for summary or self-assessment stages, when a hosted OpenAI
  model is selected. A local model keeps prompts on the computer.

To avoid both services, select a local model and Gene info `none`.

The service operators process transmitted data under their own terms and
privacy policies. Do not select those options for data that cannot be sent to
those operators.

## Other network activity

- Hugging Face may be contacted to list or download a selected local model.
  The request contains repository/file identifiers and, when supplied, a
  Hugging Face token; CoreEnrich does not attach scientific prompts or input
  files.
- Token estimates for prompts use a vocabulary file shipped with CoreEnrich.
  That estimate does not contact a tokenizer host and does not send prompt text.
- The HumanNet network file may be downloaded for human network clustering.
  Each launch tries to download a current copy. The saved file is replaced
  only after that download finishes. If the server cannot be reached, the
  last saved copy is used. Scientific identifiers are matched locally and
  are not part of that request.
- No telemetry service is built into CoreEnrich.

## Credentials

OpenAI and Hugging Face credentials are passed to the analysis worker via
process environment variables and are excluded from run parameters and
manifests.

Credential remembrance is optional and off by default:

- Windows encrypts the credential payload with current-user DPAPI and applies
  a current-user-only file ACL.
- macOS stores credentials in the current user's default Keychain (typically
  the login keychain).
- Other platforms refuse persistent credential storage.

Older plaintext `token_cache.json` data is migrated into supported secure
storage and deleted when migration succeeds.

## Local artifacts

Run directories can contain gene identifiers, phenotype labels, prompts,
model responses, reports, hashes, token-usage metadata, and
diagnostic logs. These files remain local unless the user moves or shares
them. Failed external requests and annotation availability are recorded in
provenance where available.

Deleting a run directory removes that run's artifacts. The GUI's credential
clear action removes remembered credentials and the credential-remembrance
preference. Model and network caches, custom model lists, and other files
under `~/.coreenrich` must be cleared separately.
