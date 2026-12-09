# Signed release publishing and Main Body update bootstrap

The Main Body installation downloads its updates from public GitHub Release assets. Connected client instances are outside the current rollout scope. A public source repository can host its own release assets. If the source repository is private, publish to a separate **public release repository** because clients do not send GitHub credentials.

The workflow builds Windows x86_64 and Linux x86_64. Pushing a matching `v*` tag starts it automatically; it can also be run manually from Actions. Each platform gets a directly executable Dragon binary for in-place updates, the independent updater executable, and a bootstrap archive containing both executables plus setup documentation.

## 1. Create the public release repository

Create a public GitHub repository, for example `Dragon-Releases`, under the same owner. Initialize it with a `main` branch (a README is sufficient). This repository will contain release tags and downloadable release assets only.

In the private source repository's **Settings → Secrets and variables → Actions**, configure:

### Repository variables

- `DRAGON_RELEASE_REPOSITORY`: public repository in `owner/name` form, e.g. `dontditchmitch/Dragon-Releases`.

The workflow checks that the target release repository is public. This is required because Dragon clients do not send GitHub credentials when fetching manifests or executable assets.

### Repository secrets

- `DRAGON_RELEASES_TOKEN`: a fine-grained token with **Contents: Read and write** access to the public release repository. It is used only by the release workflow to create release tags and upload assets.
- `DRAGON_UPDATE_SIGNING_KEY_HEX`: a 64-character hex-encoded Ed25519 private seed. Generate it in the next step.

## 2. Generate the signing key once

On a trusted development machine:

```powershell
python -m pip install -r scripts/requirements-release.txt
python scripts/generate_update_signing_key.py
```

The script creates `dragon-update-signing-key.hex` locally, refuses to overwrite an existing file, and prints the corresponding public key. The private seed file is ignored by Git. Copy its single 64-character value into the `DRAGON_UPDATE_SIGNING_KEY_HEX` repository secret. Do not paste the seed into chat, commit it, put it in client configuration, or upload it as a release asset.

Keep a secure offline backup of the private seed. The public key is safe to distribute; the private seed is not. Losing the seed prevents publishing updates trusted by clients using the corresponding public key. Replacing it requires a planned trust-key rotation rather than simply changing the secret.

## 3. Prepare a versioned source tag

Before publishing a release:

1. Update the package version in `Cargo.toml` and the root `dragon` package entry in `Cargo.lock`.
2. Ensure the version is a numeric dotted version such as `0.2.9`.
3. Commit and push the version change to the private Dragon repository.
4. Create and push the matching source tag, for example `v0.2.9`.

The release workflow rejects a tag unless it exactly matches the package version in `Cargo.toml`. The tag must be newer than the version installed by clients that are expected to update.

## 4. Run the signed release workflow

Open **Actions → Dragon Signed Release → Run workflow** after pushing an existing source tag. Choose the tag, select `stable`, `beta`, or `development`, and supply the minimum supported version. Publication is deliberately manual; creating or pushing a source tag does not publish a release. The selected source tag must exist in the private source repository and match `Cargo.toml`.

The workflow defaults to the source repository as the release host. For a private source repository, set the public release repository and token above. It then:

1. Builds `dragon` and `dragon-updater` on Windows and Ubuntu.
2. Creates platform bootstrap archives containing both executables and the relevant setup files.
3. Hashes each directly executable Dragon binary with SHA-256.
4. Signs a separate platform-specific manifest with the Ed25519 seed stored in the Actions secret.
5. Publishes the binaries, updater executables, bootstrap archives, manifests, and public verification key to the configured public release repository.

If the public repository, token, or signing key is not configured, publication fails safely rather than creating unsigned releases. The workflow also rejects an invalid minimum-version value.

## 5. Configure the Main Body installation

After a release succeeds, the public release repository contains:

- `manifest-windows-x86_64.json`
- `manifest-linux-x86_64.json`
- `UPDATE-PUBLIC-KEY.txt`
- Direct Dragon and updater executables
- Windows `.zip` and Linux `.tar.gz` bootstrap archives

Copy the 64-character public key from `UPDATE-PUBLIC-KEY.txt`. Configure the platform-specific manifest URL and public key in Settings → GitHub live updates (or `config/dragon.toml`). Use `https://raw.githubusercontent.com/OWNER/REPO/dragon-updates/updates/stable/manifest-windows-x86_64.json` on Windows and the matching Linux filename on Linux. Replace `stable` with the selected channel.

Windows example:

```toml
auto_update_enabled = true
update_manifest_url = "https://github.com/OWNER/Dragon-Releases/releases/download/v0.2.9/manifest-windows-x86_64.json"
update_public_key_hex = "PUBLIC_KEY_HEX_FROM_UPDATE-PUBLIC-KEY.txt"
update_channel = "stable"
```

Linux uses the same settings but points to `manifest-linux-x86_64.json`.

The Main Body's first installation must use a bootstrap archive so that `dragon-updater` is placed beside the Dragon executable. Later updates download only the directly executable Dragon binary; the separate updater performs the replacement after Dragon exits. Update discovery never installs automatically: the Main Body operator must choose **Download, verify & restart** in Dragon's Main Body Updates page. This workflow does not update connected instances.

## Operational boundaries

- The public release repository contains binaries and signed metadata, not the private source tree.
- The updater accepts only HTTPS package URLs, validates the Ed25519 manifest signature, checks the platform and version constraints, and verifies the executable's SHA-256 before handoff.
- A fresh local recovery backup is created before executable replacement. The independent updater retains the prior executable and attempts rollback if the new process fails its early startup health acknowledgement.
- That acknowledgement is not a long-term health guarantee. The previous executable is retained after a successful early acknowledgement.
- Only Windows x86_64 and Linux x86_64 packages are currently built by this workflow. Other architectures and operating systems need their own tested build jobs before being advertised.


## 6. Automatic main-branch builds (no local recompiling)

The `.github/workflows/main-updates.yml` workflow builds precompiled Windows and Linux executables whenever code is pushed to `main`. It publishes the newest executable and matching signed manifests to the rolling `main-latest` GitHub Release. The Dragon client checks this fixed release URL, downloads only its platform executable, verifies its Ed25519 signature and SHA-256 digest, then uses the already-installed `dragon-updater` helper to close, replace, and relaunch Dragon. It never downloads the source repository or invokes Cargo on the user's computer.

One-time repository configuration is required before signed packages can publish:

1. Generate the signing key pair on a trusted development machine using the commands in section 2.
2. Add the private 64-character seed as the Actions secret `DRAGON_UPDATE_SIGNING_KEY_HEX`.
3. Add the matching public 64-character key as the Actions variable `DRAGON_UPDATE_PUBLIC_KEY_HEX`.
4. Keep the private seed offline and never commit it. The workflow verifies that the public variable matches the private signing secret before publishing.

After that setup, each successful push to `main` triggers the build and publication. If the signing values are absent or do not match, the build artifacts may complete but publication fails safely; Dragon will not accept unsigned packages. The first installation still needs the bootstrap package so `dragon-updater` is installed beside Dragon. Existing installs retain their data, settings, conversations, personalities, and models because updates replace only the application executable.
