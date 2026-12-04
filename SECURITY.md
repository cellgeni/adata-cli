# Security policy

## Reporting a vulnerability

Report a vulnerability privately, through GitHub's private vulnerability
reporting: open the repository's **Security** tab and choose **Report a
vulnerability**, or go straight to
<https://github.com/cellgeni/adata-cli/security/advisories/new>. Please don't
open a public issue, pull request or discussion about it.

`adata` reads files that other people wrote: HDF5 and Zarr stores, the
formats `convert` reads, images, tables and pickles. A file that makes
`adata` run code, or read or write anywhere other than the paths a command
names, is a vulnerability. So is a way to change what a release contains,
on PyPI (`pyadata-cli`) or as the image `quay.io/cellgeni/adata-cli`. If you
are not sure whether something is one, report it privately anyway: it can
always move to a public issue.

A report helps most when it gives:

- the version (`adata --version`), and whether it came from PyPI or the image;
- the command, and a file that shows the problem, or a short script that
  writes one;
- what happened, and what you expected.

The report stays private while the fix is made. The fix comes out as a
release, with a GitHub security advisory that credits you unless you ask it
not to.

## Supported versions

Fixes go into a new release of the newest minor version, 0.17 at present.
Older releases are not patched: upgrade with `pip install -U pyadata-cli`, or
pull the image's `:latest`.

## Pickles

pycisTopic pickles are trusted input: read one only from a source you would
trust with the data itself. `adata` reads them through an allowlist rather
than running them, and checks what it builds from them
([why and how](https://cellgeni.github.io/adata-cli/reference/formats/cistopic/#pickles-are-trusted-input)).
A pickle that gets past those checks is worth reporting.
