//! Where the node's voice key lives: the OS keychain (macOS Keychain, Windows Credential Manager, or the
//! Secret Service on Linux and the BSDs). Never `node.toml`, never a file beside the voices, and no
//! fallback: a node that cannot reach a keychain holds no voices ([`super::store::VoiceStore`] reports
//! `unavailable`).
//!
//! Tests use [`MemoryKeys`], which keeps the key in process memory; nothing selects it from configuration.

use std::fmt;
use std::sync::{Arc, Mutex};

use keyring_core::{CredentialStore, Entry, Error as KcError};
use zeroize::Zeroizing;

/// A 256-bit key, wiped on drop.
pub type Key = Zeroizing<[u8; 32]>;

/// The keychain could not be reached or refused (its message names no key bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyError(pub String);

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KeyError {}

/// The node key that wraps every voice's own key.
pub trait KeyProvider: Send + Sync + fmt::Debug {
    /// The key, `None` when none has been made yet; an error when the keychain cannot be used at all.
    fn load(&self) -> Result<Option<Key>, KeyError>;
    /// Makes a random key and keeps it. Called only when a voice is first added and [`Self::load`] found none.
    fn create(&self) -> Result<Key, KeyError>;
}

fn random_key() -> Result<Key, KeyError> {
    let mut k = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut k[..]).map_err(|e| KeyError(format!("no random numbers for a key: {e}")))?;
    Ok(k)
}

/// The OS keychain, or any `keyring-core` store.
#[derive(Clone)]
pub struct OsKeyring {
    store: Arc<CredentialStore>,
    service: String,
    name: String,
}

impl fmt::Debug for OsKeyring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OsKeyring").field("service", &self.service).field("name", &self.name).finish_non_exhaustive()
    }
}

/// The keychain entry: service `ymir`, name `voices-node-key`.
pub const SERVICE: &str = "ymir";
pub const ENTRY: &str = "voices-node-key";

impl OsKeyring {
    /// This platform's keychain.
    pub fn native() -> Result<Self, KeyError> {
        Ok(Self { store: native_store()?, service: SERVICE.into(), name: ENTRY.into() })
    }

    /// This platform's keychain under another service and entry name: for checking the real backend with a
    /// throwaway entry (`tests/real_keyring.rs`), never for a node.
    pub fn native_named(service: &str, name: &str) -> Result<Self, KeyError> {
        Ok(Self { store: native_store()?, service: service.into(), name: name.into() })
    }

    /// Deletes this entry from the keychain (the throwaway entries of `tests/real_keyring.rs`).
    pub fn delete_entry(&self) -> Result<(), KeyError> {
        match self.entry()?.delete_credential() {
            Ok(()) | Err(KcError::NoEntry) => Ok(()),
            Err(e) => Err(kc(e)),
        }
    }

    /// Any `keyring-core` store (`keyring_core::mock::Store` in tests).
    pub fn with_store(store: Arc<CredentialStore>) -> Self {
        Self { store, service: SERVICE.into(), name: ENTRY.into() }
    }

    fn entry(&self) -> Result<Entry, KeyError> {
        Entry::new_in_store(&self.store, &self.service, &self.name).map_err(kc)
    }
}

fn kc(e: KcError) -> KeyError {
    KeyError(format!("the OS keychain: {e}"))
}

#[cfg(target_os = "macos")]
fn native_store() -> Result<Arc<CredentialStore>, KeyError> {
    let s: Arc<CredentialStore> = apple_native_keyring_store::keychain::Store::new().map_err(kc)?;
    Ok(s)
}

#[cfg(target_os = "windows")]
fn native_store() -> Result<Arc<CredentialStore>, KeyError> {
    let s: Arc<CredentialStore> = windows_native_keyring_store::Store::new().map_err(kc)?;
    Ok(s)
}

#[cfg(all(unix, not(any(target_os = "macos", target_os = "ios", target_os = "android"))))]
fn native_store() -> Result<Arc<CredentialStore>, KeyError> {
    let s: Arc<CredentialStore> = zbus_secret_service_keyring_store::Store::new().map_err(kc)?;
    Ok(s)
}

#[cfg(not(any(target_os = "macos", target_os = "windows", all(unix, not(any(target_os = "macos", target_os = "ios", target_os = "android"))))))]
fn native_store() -> Result<Arc<CredentialStore>, KeyError> {
    Err(KeyError("no OS keychain on this platform".into()))
}

impl KeyProvider for OsKeyring {
    fn load(&self) -> Result<Option<Key>, KeyError> {
        match self.entry()?.get_secret() {
            Ok(b) => {
                let b = Zeroizing::new(b);
                let mut k = Zeroizing::new([0u8; 32]);
                if b.len() != 32 {
                    return Err(KeyError("the keychain's voice key is not 32 bytes".into()));
                }
                k.copy_from_slice(&b);
                Ok(Some(k))
            }
            Err(KcError::NoEntry) => Ok(None),
            Err(e) => Err(kc(e)),
        }
    }

    fn create(&self) -> Result<Key, KeyError> {
        let k = random_key()?;
        self.entry()?.set_secret(&k[..]).map_err(kc)?;
        Ok(k)
    }
}

/// The OS keychain, opened on first use (a node that never touches a voice never talks to the keychain, so a
/// headless box with no Secret Service starts as it always did). A failed open is retried on the next call.
#[derive(Debug, Default)]
pub struct NativeKeyring {
    inner: Mutex<Option<OsKeyring>>,
}

impl NativeKeyring {
    pub fn new() -> Self {
        Self::default()
    }

    fn get(&self) -> Result<OsKeyring, KeyError> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = g.as_ref() {
            return Ok(k.clone());
        }
        let k = OsKeyring::native()?;
        *g = Some(k.clone());
        Ok(k)
    }
}

impl KeyProvider for NativeKeyring {
    fn load(&self) -> Result<Option<Key>, KeyError> {
        self.get()?.load()
    }

    fn create(&self) -> Result<Key, KeyError> {
        self.get()?.create()
    }
}

/// A key held in process memory only, for tests: `MemoryKeys::new()` works, [`MemoryKeys::unavailable`]
/// plays a node with no keychain, and [`MemoryKeys::forget`] a keychain that lost the key.
#[derive(Debug, Default)]
pub struct MemoryKeys {
    key: Mutex<Option<[u8; 32]>>,
    unavailable: Option<String>,
}

impl MemoryKeys {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Every call fails with `reason`, as on a headless box with no Secret Service.
    pub fn unavailable(reason: &str) -> Arc<Self> {
        Arc::new(Self { key: Mutex::new(None), unavailable: Some(reason.into()) })
    }

    /// Drops the key, as a wiped keychain would.
    pub fn forget(&self) {
        *self.key.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl KeyProvider for MemoryKeys {
    fn load(&self) -> Result<Option<Key>, KeyError> {
        if let Some(r) = &self.unavailable {
            return Err(KeyError(r.clone()));
        }
        Ok(self.key.lock().unwrap_or_else(|e| e.into_inner()).map(Zeroizing::new))
    }

    fn create(&self) -> Result<Key, KeyError> {
        if let Some(r) = &self.unavailable {
            return Err(KeyError(r.clone()));
        }
        let k = random_key()?;
        *self.key.lock().unwrap_or_else(|e| e.into_inner()) = Some(*k);
        Ok(k)
    }
}
