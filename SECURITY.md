# Reporting security issues

Use [GitHub private vulnerability reporting](https://github.com/gustavorubim/dory-kernel/security/advisories/new) if available. Otherwise, contact the maintainer privately through a contact method on the [maintainer profile](https://github.com/gustavorubim). If neither route is available, open an issue requesting a private channel without including sensitive details.

Include the affected commit, platform, impact and a minimal reproduction. Remove personal prompts, credentials, model files and private paths from attachments.

The engines are local research programs. Run them with trusted model files and trusted JSON requests. The logits interface writes to a caller-supplied path. Keep the baseline server bound to loopback and inspect experiment branches before building or judging them.
