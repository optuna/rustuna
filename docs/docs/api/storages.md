# rustuna.storages

## Storage Implementations

::: rustuna.storages.InMemoryStorage

::: rustuna.storages.SQLite3Storage

::: rustuna.storages.JournalFileStorage

::: rustuna.storages.CachedStorage

## Storage Protocols

::: rustuna.storages.StorageProtocol

::: rustuna.storages.CachedStorageBackend

## Journal File Locks

Lock objects for [JournalFileStorage][rustuna.storages.JournalFileStorage] live in `rustuna.storages.journal`, the same module path as in Optuna.

::: rustuna.storages.journal.JournalFileSymlinkLock

::: rustuna.storages.journal.JournalFileOpenLock

::: rustuna.storages.journal.JournalFileLockProtocol
