use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;

use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::rngs::OsRng;
use rand::RngCore;

const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;

/// Generate a fresh 256-bit master key encoded as unpadded base64url.
pub fn generate_master_key() -> String {
    let mut key = [0u8; KEY_LEN];
    OsRng.fill_bytes(&mut key);
    URL_SAFE_NO_PAD.encode(key)
}

/// Default path for the master key file (`~/.tether/secret.key`).
pub fn default_key_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".tether").join("secret.key"))
}

/// Load the master key from `TETHER_SECRET_KEY` env var first, then `~/.tether/secret.key`.
pub fn load_master_key() -> Option<String> {
    if let Ok(val) = std::env::var("TETHER_SECRET_KEY") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    let path = default_key_path()?;
    let contents = fs::read_to_string(path).ok()?;
    let trimmed = contents.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Save the master key to `~/.tether/secret.key` with `0600` permissions on Unix.
pub fn save_master_key(key: &str) -> io::Result<PathBuf> {
    let path = default_key_path().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "HOME environment variable is not set",
        )
    })?;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    write_secret_file(&path, format!("{}\n", key.trim()).as_bytes())?;
    Ok(path)
}

/// Write sensitive bytes to `path`, creating parent directories and enforcing `0600` on Unix.
pub fn write_secret_file(path: &std::path::Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }

    #[cfg(not(unix))]
    {
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }

    Ok(())
}

fn decode_key(key_b64: &str) -> Result<[u8; KEY_LEN], String> {
    let decoded = URL_SAFE_NO_PAD
        .decode(key_b64.trim())
        .map_err(|e| format!("invalid base64url master key: {e}"))?;
    if decoded.len() != KEY_LEN {
        return Err(format!(
            "invalid master key length: expected {KEY_LEN} bytes, got {}",
            decoded.len()
        ));
    }
    let mut key = [0u8; KEY_LEN];
    key.copy_from_slice(&decoded);
    Ok(key)
}

/// Encrypt plaintext bytes with AES-256-GCM using a fresh random 12-byte nonce.
/// Returns `(ciphertext_b64, nonce_b64)` encoded as unpadded base64url.
pub fn encrypt_bytes(plaintext: &[u8], key_b64: &str) -> Result<(String, String), String> {
    let key = decode_key(key_b64)?;
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|e| format!("failed to initialize AES-256-GCM cipher: {e}"))?;

    let mut nonce_bytes = [0u8; NONCE_LEN];
    OsRng.fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from(nonce_bytes);

    let ciphertext = cipher
        .encrypt(&nonce, plaintext)
        .map_err(|e| format!("encryption failed: {e}"))?;

    Ok((
        URL_SAFE_NO_PAD.encode(ciphertext),
        URL_SAFE_NO_PAD.encode(nonce_bytes),
    ))
}

/// Decrypt base64url-encoded AES-256-GCM ciphertext and nonce back into plaintext bytes.
pub fn decrypt_bytes(
    ciphertext_b64: &str,
    nonce_b64: &str,
    key_b64: &str,
) -> Result<Vec<u8>, String> {
    let key = decode_key(key_b64)?;
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|e| format!("failed to initialize AES-256-GCM cipher: {e}"))?;

    let nonce_vec = URL_SAFE_NO_PAD
        .decode(nonce_b64.trim())
        .map_err(|e| format!("invalid base64url nonce: {e}"))?;
    if nonce_vec.len() != NONCE_LEN {
        return Err(format!(
            "invalid nonce length: expected {NONCE_LEN} bytes, got {}",
            nonce_vec.len()
        ));
    }
    let mut nonce_bytes = [0u8; NONCE_LEN];
    nonce_bytes.copy_from_slice(&nonce_vec);
    let nonce = Nonce::from(nonce_bytes);

    let ciphertext = URL_SAFE_NO_PAD
        .decode(ciphertext_b64.trim())
        .map_err(|e| format!("invalid base64url ciphertext: {e}"))?;

    cipher
        .decrypt(&nonce, ciphertext.as_ref())
        .map_err(|_| "decryption failed: wrong key or tampered ciphertext".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_encrypt_decrypt() {
        let key = generate_master_key();
        let plaintext = b"sk-test-1234567890-super-secret-token";

        let (ct, nonce) = encrypt_bytes(plaintext, &key).expect("encryption should succeed");
        let decrypted = decrypt_bytes(&ct, &nonce, &key).expect("decryption should succeed");

        assert_eq!(decrypted, plaintext);

        // Encrypting the same plaintext twice should produce different nonces and ciphertexts.
        let (ct2, nonce2) = encrypt_bytes(plaintext, &key).expect("second encryption should succeed");
        assert_ne!(nonce, nonce2);
        assert_ne!(ct, ct2);
    }

    #[test]
    fn wrong_key_fails_decryption() {
        let key1 = generate_master_key();
        let key2 = generate_master_key();
        let plaintext = b"{\"access_token\": \"secret\"}";

        let (ct, nonce) = encrypt_bytes(plaintext, &key1).expect("encryption should succeed");
        let err = decrypt_bytes(&ct, &nonce, &key2).expect_err("wrong key must fail decryption");
        assert!(err.contains("decryption failed"));
    }

    #[test]
    fn tampered_ciphertext_fails_decryption() {
        let key = generate_master_key();
        let plaintext = b"sensitive payload";

        let (ct, nonce) = encrypt_bytes(plaintext, &key).expect("encryption should succeed");
        let mut raw_ct = URL_SAFE_NO_PAD.decode(&ct).expect("valid base64url");
        raw_ct[0] ^= 0xff;
        let tampered_ct = URL_SAFE_NO_PAD.encode(raw_ct);

        let err = decrypt_bytes(&tampered_ct, &nonce, &key)
            .expect_err("tampered ciphertext must fail decryption");
        assert!(err.contains("decryption failed"));
    }
}
