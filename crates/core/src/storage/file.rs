//! File-based storage for native platforms
//!
//! Provides persistent storage with compression, atomic writes,
//! and metadata management.
//!
//! # Features
//!
//! - **Atomic Writes**: Write to temporary files and rename to prevent corruption
//! - **Compression**: Configurable compression codecs for space efficiency
//! - **Metadata Tracking**: Store creation time, update time, and compression stats
//! - **Type Safety**: Separate methods for documents and indices
//!
//! # Examples
//!
//! ```no_run
//! use foxstash_core::storage::file::{FileStorage};
//! use foxstash_core::storage::compression::Codec;
//! use foxstash_core::Document;
//!
//! # fn main() -> foxstash_core::Result<()> {
//! // Create storage with default codec (None)
//! let storage = FileStorage::new("/tmp/rag_storage")?;
//!
//! // Or with compression
//! let storage = FileStorage::with_codec("/tmp/rag_storage", Codec::Gzip)?;
//!
//! // Save a document
//! let doc = Document {
//!     id: "doc1".to_string(),
//!     content: "Hello world".to_string(),
//!     embedding: vec![0.1; 384],
//!     metadata: None,
//! };
//! let stats = storage.save_document("doc1", &doc)?;
//! println!("Compression ratio: {:.2}", stats.ratio);
//!
//! // Load it back
//! let loaded = storage.load_document("doc1")?;
//! assert_eq!(loaded.id, "doc1");
//!
//! // List all stored items
//! let items = storage.list()?;
//! println!("Stored items: {:?}", items);
//! # Ok(())
//! # }
//! ```

#![cfg(not(target_arch = "wasm32"))]

use crate::storage::compression::{self, Codec, CompressionStats};
use crate::{Document, RagError, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const STORAGE_VERSION: u32 = 2;
const DATA_EXTENSION: &str = "data";
const META_EXTENSION: &str = "meta";
const TMP_EXTENSION: &str = "tmp";
static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Metadata for stored items
///
/// Contains information about the stored item including version,
/// timestamps, and compression statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageMetadata {
    /// Storage format version
    pub version: u32,
    /// Unix timestamp when item was created
    pub created_at: u64,
    /// Unix timestamp when item was last updated
    pub updated_at: u64,
    /// Type of stored item ("document", "flat_index", "hnsw_index")
    pub item_type: String,
    /// Compression codec used
    pub compression: Codec,
    /// Original size before compression (bytes)
    pub original_size: usize,
    /// Compressed size after compression (bytes)
    pub compressed_size: usize,
}

impl StorageMetadata {
    /// Create new metadata
    fn new(
        item_type: String,
        compression: Codec,
        original_size: usize,
        compressed_size: usize,
    ) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        Self {
            version: STORAGE_VERSION,
            created_at: now,
            updated_at: now,
            item_type,
            compression,
            original_size,
            compressed_size,
        }
    }

    /// Update the updated_at timestamp
    fn touch(&mut self) {
        self.updated_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
    }
}

/// File-based storage manager
///
/// Manages persistent storage of documents and indices on the filesystem.
/// Uses atomic writes to prevent corruption and supports configurable compression.
///
/// # Directory Structure
///
/// ```text
/// base_path/
/// ├── doc1.data       # Serialized and compressed document
/// ├── doc1.meta       # Metadata for document
/// ├── index1.data     # Serialized and compressed index
/// └── index1.meta     # Metadata for index
/// ```
#[derive(Debug)]
pub struct FileStorage {
    base_path: PathBuf,
    codec: Codec,
}

impl FileStorage {
    /// Create new file storage at the specified path
    ///
    /// Creates the directory if it doesn't exist. Uses no compression by default.
    ///
    /// # Arguments
    ///
    /// * `base_path` - Directory path for storage
    ///
    /// # Returns
    ///
    /// * `Result<Self>` - New FileStorage instance
    ///
    /// # Errors
    ///
    /// Returns error if directory creation fails or path is invalid.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// let storage = FileStorage::new("/tmp/my_storage").unwrap();
    /// ```
    pub fn new(base_path: impl AsRef<Path>) -> Result<Self> {
        Self::with_codec(base_path, Codec::None)
    }

    /// Create file storage with specific compression codec
    ///
    /// # Arguments
    ///
    /// * `base_path` - Directory path for storage
    /// * `codec` - Compression codec to use
    ///
    /// # Returns
    ///
    /// * `Result<Self>` - New FileStorage instance
    ///
    /// # Errors
    ///
    /// Returns error if directory creation fails or path is invalid.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # use foxstash_core::storage::compression::Codec;
    /// let storage = FileStorage::with_codec("/tmp/my_storage", Codec::Gzip).unwrap();
    /// ```
    pub fn with_codec(base_path: impl AsRef<Path>, codec: Codec) -> Result<Self> {
        let base_path = base_path.as_ref().to_path_buf();

        // Create directory if it doesn't exist
        if !base_path.exists() {
            fs::create_dir_all(&base_path).map_err(|e| {
                RagError::StorageError(format!("Failed to create storage directory: {}", e))
            })?;
        }

        // Verify it's a directory
        if !base_path.is_dir() {
            return Err(RagError::StorageError(format!(
                "Storage path is not a directory: {}",
                base_path.display()
            )));
        }

        Ok(Self { base_path, codec })
    }

    /// Save document with compression
    ///
    /// # Arguments
    ///
    /// * `id` - Unique identifier for the document
    /// * `document` - Document to save
    ///
    /// # Returns
    ///
    /// * `Result<CompressionStats>` - Compression statistics
    ///
    /// # Errors
    ///
    /// Returns error if serialization or writing fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # use foxstash_core::Document;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// let doc = Document {
    ///     id: "doc1".to_string(),
    ///     content: "Test".to_string(),
    ///     embedding: vec![0.1; 384],
    ///     metadata: None,
    /// };
    /// let stats = storage.save_document("doc1", &doc)?;
    /// println!("Saved with ratio: {:.2}", stats.ratio);
    /// # Ok(())
    /// # }
    /// ```
    pub fn save_document(&self, id: &str, document: &Document) -> Result<CompressionStats> {
        Self::validate_item_name(id)?;

        // Use JSON serialization for documents because they contain serde_json::Value metadata
        let serialized = serde_json::to_vec(document)
            .map_err(|e| RagError::StorageError(format!("JSON serialization failed: {}", e)))?;

        // Compress the data
        let (compressed, stats) = compression::compress_with(&serialized, self.codec)
            .map_err(|e| RagError::StorageError(format!("Compression failed: {}", e)))?;

        // Create or update metadata
        let metadata = if self.exists(id) {
            let mut meta = self.get_metadata(id)?;
            meta.touch();
            meta.original_size = stats.original_size;
            meta.compressed_size = stats.compressed_size;
            meta.compression = stats.codec;
            meta
        } else {
            StorageMetadata::new(
                "document".to_string(),
                stats.codec,
                stats.original_size,
                stats.compressed_size,
            )
        };

        // Save data file atomically
        let data_path = self.item_path(id);
        self.write_atomic(&data_path, &compressed)?;

        // Save metadata file atomically
        let meta_path = self.metadata_path(id);
        let meta_bytes = serde_json::to_vec(&metadata)
            .map_err(|e| RagError::StorageError(format!("metadata serialize failed: {}", e)))?;
        self.write_atomic(&meta_path, &meta_bytes)?;

        Ok(stats)
    }

    /// Load document
    ///
    /// # Arguments
    ///
    /// * `id` - Unique identifier for the document
    ///
    /// # Returns
    ///
    /// * `Result<Document>` - Loaded document
    ///
    /// # Errors
    ///
    /// Returns error if document doesn't exist or deserialization fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// let doc = storage.load_document("doc1")?;
    /// println!("Loaded: {}", doc.id);
    /// # Ok(())
    /// # }
    /// ```
    pub fn load_document(&self, id: &str) -> Result<Document> {
        Self::validate_item_name(id)?;

        // Check if item exists
        if !self.exists(id) {
            return Err(RagError::StorageError(format!(
                "Document not found: {}",
                id
            )));
        }

        // Load metadata
        let metadata = self.get_metadata(id)?;

        // Check version compatibility
        if metadata.version != STORAGE_VERSION {
            return Err(RagError::StorageError(format!(
                "Incompatible storage version: expected {}, got {}",
                STORAGE_VERSION, metadata.version
            )));
        }

        // Load data file
        let data_path = self.item_path(id);
        let mut file = File::open(&data_path)?;
        let mut compressed = Vec::new();
        file.read_to_end(&mut compressed)?;

        // Verify size matches metadata
        if compressed.len() != metadata.compressed_size {
            return Err(RagError::StorageError(format!(
                "Data corruption detected: size mismatch for {}",
                id
            )));
        }

        // Decompress (codec detected automatically from header)
        let decompressed = compression::decompress(&compressed)
            .map_err(|e| RagError::StorageError(format!("Decompression failed: {}", e)))?;

        // Deserialize using JSON
        let document: Document = serde_json::from_slice(&decompressed)
            .map_err(|e| RagError::StorageError(format!("JSON deserialization failed: {}", e)))?;

        Ok(document)
    }

    /// Save FlatIndex
    ///
    /// # Arguments
    ///
    /// * `name` - Name for the index
    /// * `index` - FlatIndex to save
    ///
    /// # Returns
    ///
    /// * `Result<CompressionStats>` - Compression statistics
    ///
    /// # Errors
    ///
    /// Returns error if serialization or writing fails.
    pub fn save_flat_index(
        &self,
        name: &str,
        index: &FlatIndexWrapper,
    ) -> Result<CompressionStats> {
        Self::validate_item_name(name)?;
        self.save_with_metadata(name, index, "flat_index")
    }

    /// Load FlatIndex
    ///
    /// # Arguments
    ///
    /// * `name` - Name of the index
    ///
    /// # Returns
    ///
    /// * `Result<FlatIndex>` - Loaded index
    ///
    /// # Errors
    ///
    /// Returns error if index doesn't exist or deserialization fails.
    pub fn load_flat_index(&self, name: &str) -> Result<FlatIndexWrapper> {
        Self::validate_item_name(name)?;
        self.load_with_metadata(name)
    }

    /// Save HNSWIndex
    ///
    /// # Arguments
    ///
    /// * `name` - Name for the index
    /// * `index` - HNSWIndex to save
    ///
    /// # Returns
    ///
    /// * `Result<CompressionStats>` - Compression statistics
    ///
    /// # Errors
    ///
    /// Returns error if serialization or writing fails.
    pub fn save_hnsw_index(
        &self,
        name: &str,
        index: &HNSWIndexWrapper,
    ) -> Result<CompressionStats> {
        Self::validate_item_name(name)?;
        self.save_with_metadata(name, index, "hnsw_index")
    }

    /// Load HNSWIndex
    ///
    /// # Arguments
    ///
    /// * `name` - Name of the index
    ///
    /// # Returns
    ///
    /// * `Result<HNSWIndex>` - Loaded index
    ///
    /// # Errors
    ///
    /// Returns error if index doesn't exist or deserialization fails.
    pub fn load_hnsw_index(&self, name: &str) -> Result<HNSWIndexWrapper> {
        Self::validate_item_name(name)?;
        self.load_with_metadata(name)
    }

    /// Delete item from storage
    ///
    /// Removes both the data and metadata files.
    ///
    /// # Arguments
    ///
    /// * `name` - Name of the item to delete
    ///
    /// # Returns
    ///
    /// * `Result<()>` - Ok if successful
    ///
    /// # Errors
    ///
    /// Returns error if deletion fails. Does not error if item doesn't exist.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// storage.delete("doc1")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn delete(&self, name: &str) -> Result<()> {
        Self::validate_item_name(name)?;

        let data_path = self.item_path(name);
        let meta_path = self.metadata_path(name);

        // Delete data file if it exists
        if data_path.exists() {
            fs::remove_file(&data_path).map_err(|e| {
                RagError::StorageError(format!("Failed to delete data file: {}", e))
            })?;
        }

        // Delete metadata file if it exists
        if meta_path.exists() {
            fs::remove_file(&meta_path).map_err(|e| {
                RagError::StorageError(format!("Failed to delete metadata file: {}", e))
            })?;
        }

        Ok(())
    }

    /// List all items in storage
    ///
    /// Returns names of all stored items (without extensions).
    ///
    /// # Returns
    ///
    /// * `Result<Vec<String>>` - List of item names
    ///
    /// # Errors
    ///
    /// Returns error if directory reading fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// let items = storage.list()?;
    /// for item in items {
    ///     println!("Found: {}", item);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn list(&self) -> Result<Vec<String>> {
        let entries = fs::read_dir(&self.base_path).map_err(|e| {
            RagError::StorageError(format!("Failed to read storage directory: {}", e))
        })?;

        let mut names = std::collections::HashSet::new();

        for entry in entries {
            let entry = entry.map_err(|e| {
                RagError::StorageError(format!("Failed to read directory entry: {}", e))
            })?;

            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension() {
                    if ext == DATA_EXTENSION || ext == META_EXTENSION {
                        if let Some(stem) = path.file_stem() {
                            if let Some(name) = stem.to_str() {
                                names.insert(name.to_string());
                            }
                        }
                    }
                }
            }
        }

        let mut result: Vec<String> = names.into_iter().collect();
        result.sort();
        Ok(result)
    }

    /// Get metadata for an item
    ///
    /// # Arguments
    ///
    /// * `name` - Name of the item
    ///
    /// # Returns
    ///
    /// * `Result<StorageMetadata>` - Item metadata
    ///
    /// # Errors
    ///
    /// Returns error if metadata doesn't exist or can't be read.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// let meta = storage.get_metadata("doc1")?;
    /// println!("Type: {}, Size: {} bytes", meta.item_type, meta.compressed_size);
    /// # Ok(())
    /// # }
    /// ```
    pub fn get_metadata(&self, name: &str) -> Result<StorageMetadata> {
        Self::validate_item_name(name)?;

        let meta_path = self.metadata_path(name);

        if !meta_path.exists() {
            return Err(RagError::StorageError(format!(
                "Metadata not found for item: {}",
                name
            )));
        }

        let mut file = File::open(&meta_path)?;
        let mut contents = Vec::new();
        file.read_to_end(&mut contents)?;

        // Try JSON first (v2+), fall back to bincode for v1 metadata files.
        let metadata: StorageMetadata = serde_json::from_slice(&contents)
            .or_else(|_| bincode::deserialize::<StorageMetadata>(&contents))
            .map_err(|e| RagError::StorageError(format!("metadata deserialize failed: {}", e)))?;
        Ok(metadata)
    }

    /// Get total storage size in bytes
    ///
    /// Calculates the sum of all data and metadata files.
    ///
    /// # Returns
    ///
    /// * `Result<u64>` - Total size in bytes
    ///
    /// # Errors
    ///
    /// Returns error if directory reading fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// let size = storage.total_size()?;
    /// println!("Storage uses {} bytes", size);
    /// # Ok(())
    /// # }
    /// ```
    pub fn total_size(&self) -> Result<u64> {
        let entries = fs::read_dir(&self.base_path).map_err(|e| {
            RagError::StorageError(format!("Failed to read storage directory: {}", e))
        })?;

        let mut total = 0u64;

        for entry in entries {
            let entry = entry.map_err(|e| {
                RagError::StorageError(format!("Failed to read directory entry: {}", e))
            })?;

            let metadata = entry.metadata()?;
            if metadata.is_file() {
                total += metadata.len();
            }
        }

        Ok(total)
    }

    /// Clear all storage
    ///
    /// Removes all data and metadata files from storage.
    ///
    /// # Returns
    ///
    /// * `Result<()>` - Ok if successful
    ///
    /// # Errors
    ///
    /// Returns error if file deletion fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// storage.clear()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn clear(&self) -> Result<()> {
        let entries = fs::read_dir(&self.base_path).map_err(|e| {
            RagError::StorageError(format!("Failed to read storage directory: {}", e))
        })?;

        for entry in entries {
            let entry = entry.map_err(|e| {
                RagError::StorageError(format!("Failed to read directory entry: {}", e))
            })?;

            let path = entry.path();
            if path.is_file() {
                fs::remove_file(&path)
                    .map_err(|e| RagError::StorageError(format!("Failed to delete file: {}", e)))?;
            }
        }

        Ok(())
    }

    /// Check if item exists in storage
    ///
    /// # Arguments
    ///
    /// * `name` - Name of the item
    ///
    /// # Returns
    ///
    /// * `bool` - true if item exists
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use foxstash_core::storage::file::FileStorage;
    /// # fn main() -> foxstash_core::Result<()> {
    /// let storage = FileStorage::new("/tmp/storage")?;
    /// if storage.exists("doc1") {
    ///     println!("Document exists!");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn exists(&self, name: &str) -> bool {
        if Self::is_invalid_item_name(name) {
            return false;
        }
        self.item_path(name).exists() && self.metadata_path(name).exists()
    }

    // Internal helper methods

    fn is_invalid_item_name(name: &str) -> bool {
        if name.is_empty() {
            return true;
        }

        // Reject null bytes (could truncate paths in C-based syscalls)
        if name.contains('\0') {
            return true;
        }

        // Reject path separators on all platforms (storage files may be portable).
        // On Unix, `\` is a valid filename char but we reject it for cross-platform safety.
        if name.contains('/') || name.contains('\\') {
            return true;
        }

        let path = Path::new(name);
        if path.is_absolute() {
            return true;
        }

        // Must be exactly one normal component (no separators, no .., no .)
        let mut components = path.components();
        match components.next() {
            Some(Component::Normal(_)) => {
                if components.next().is_some() {
                    return true;
                }
            }
            _ => return true,
        }

        // Reject Windows reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9).
        // These are reserved with or without an extension (e.g. "CON.txt" is also invalid).
        // Use the part before the first dot as the base name, since Windows treats
        // "NUL.tar.gz" the same as "NUL".
        let base_name = name.split('.').next().unwrap_or(name);
        let stem_upper = base_name.to_ascii_uppercase();
        let is_reserved = matches!(
            stem_upper.as_str(),
            "CON"
                | "PRN"
                | "AUX"
                | "NUL"
                | "COM1"
                | "COM2"
                | "COM3"
                | "COM4"
                | "COM5"
                | "COM6"
                | "COM7"
                | "COM8"
                | "COM9"
                | "LPT1"
                | "LPT2"
                | "LPT3"
                | "LPT4"
                | "LPT5"
                | "LPT6"
                | "LPT7"
                | "LPT8"
                | "LPT9"
        );
        if is_reserved {
            return true;
        }

        false
    }

    fn validate_item_name(name: &str) -> Result<()> {
        if Self::is_invalid_item_name(name) {
            return Err(RagError::StorageError(format!(
                "Invalid item name: '{}'. Names must be a single path segment",
                name
            )));
        }
        Ok(())
    }

    /// Get path for item data file
    fn item_path(&self, name: &str) -> PathBuf {
        self.base_path.join(format!("{}.{}", name, DATA_EXTENSION))
    }

    /// Get path for item metadata file
    fn metadata_path(&self, name: &str) -> PathBuf {
        self.base_path.join(format!("{}.{}", name, META_EXTENSION))
    }

    /// Atomic write: write to temp file, then rename
    ///
    /// This ensures that even if the process crashes during write,
    /// the original file is not corrupted.
    ///
    /// # Arguments
    ///
    /// * `path` - Target file path
    /// * `data` - Data to write
    ///
    /// # Returns
    ///
    /// * `Result<()>` - Ok if successful
    ///
    /// # Errors
    ///
    /// Returns error if write or rename fails.
    fn write_atomic(&self, path: &Path, data: &[u8]) -> Result<()> {
        // Create temp file path
        let filename = path.file_name().and_then(|f| f.to_str()).unwrap_or("item");
        let counter = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_file_name(format!(
            "{}.{}.{}.{}",
            filename,
            std::process::id(),
            counter,
            TMP_EXTENSION
        ));

        // Write to temp file
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(data)?;
            file.sync_all()?; // Ensure data is flushed to disk
        }

        // Atomically rename temp to final
        fs::rename(&tmp_path, path).map_err(|e| {
            // Try to clean up temp file if rename fails
            let _ = fs::remove_file(&tmp_path);
            RagError::IoError(e)
        })?;

        Ok(())
    }

    /// Save item with metadata
    ///
    /// Generic method for saving any serializable item with metadata tracking.
    fn save_with_metadata<T: Serialize>(
        &self,
        name: &str,
        item: &T,
        item_type: &str,
    ) -> Result<CompressionStats> {
        // Serialize the item
        let serialized = serde_json::to_vec(item)
            .map_err(|e| RagError::StorageError(format!("JSON serialization failed: {}", e)))?;

        // Compress the data
        let (compressed, stats) = compression::compress_with(&serialized, self.codec)
            .map_err(|e| RagError::StorageError(format!("Compression failed: {}", e)))?;

        // Create or update metadata
        let metadata = if self.exists(name) {
            let mut meta = self.get_metadata(name)?;
            meta.touch();
            meta.original_size = stats.original_size;
            meta.compressed_size = stats.compressed_size;
            meta.compression = stats.codec;
            meta
        } else {
            StorageMetadata::new(
                item_type.to_string(),
                stats.codec,
                stats.original_size,
                stats.compressed_size,
            )
        };

        // Save data file atomically
        let data_path = self.item_path(name);
        self.write_atomic(&data_path, &compressed)?;

        // Save metadata file atomically
        let meta_path = self.metadata_path(name);
        let meta_bytes = serde_json::to_vec(&metadata)
            .map_err(|e| RagError::StorageError(format!("metadata serialize failed: {}", e)))?;
        self.write_atomic(&meta_path, &meta_bytes)?;

        Ok(stats)
    }

    /// Load item with metadata check
    ///
    /// Generic method for loading any deserializable item with metadata verification.
    fn load_with_metadata<T: for<'de> Deserialize<'de>>(&self, name: &str) -> Result<T> {
        // Check if item exists
        if !self.exists(name) {
            return Err(RagError::StorageError(format!("Item not found: {}", name)));
        }

        // Load metadata
        let metadata = self.get_metadata(name)?;

        // Check version compatibility
        if metadata.version != STORAGE_VERSION {
            return Err(RagError::StorageError(format!(
                "Incompatible storage version: expected {}, got {}",
                STORAGE_VERSION, metadata.version
            )));
        }

        // Load data file
        let data_path = self.item_path(name);
        let mut file = File::open(&data_path)?;
        let mut compressed = Vec::new();
        file.read_to_end(&mut compressed)?;

        // Verify size matches metadata
        if compressed.len() != metadata.compressed_size {
            return Err(RagError::StorageError(format!(
                "Data corruption detected: size mismatch for {}",
                name
            )));
        }

        // Decompress (codec detected automatically from header)
        let decompressed = compression::decompress(&compressed)
            .map_err(|e| RagError::StorageError(format!("Decompression failed: {}", e)))?;

        // Deserialize
        let item: T = serde_json::from_slice::<T>(&decompressed)
            .map_err(|e| RagError::StorageError(format!("JSON deserialization failed: {}", e)))?;

        Ok(item)
    }
}

/// Wrapper for FlatIndex to enable serialization
///
/// Since FlatIndex uses HashMap internally, we need to ensure it's serializable.
/// This wrapper provides serialization support.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatIndexWrapper {
    pub embedding_dim: usize,
    pub documents: Vec<Document>,
}

impl FlatIndexWrapper {
    /// Create wrapper from FlatIndex
    pub fn from_index(index: &crate::index::FlatIndex) -> Self {
        Self {
            embedding_dim: index.embedding_dim(),
            documents: index.get_all_documents(),
        }
    }

    /// Convert wrapper to FlatIndex
    pub fn to_index(&self) -> Result<crate::index::FlatIndex> {
        let mut index = crate::index::FlatIndex::new(self.embedding_dim);
        index.add_batch(self.documents.clone())?;
        Ok(index)
    }
}

/// Wrapper for HNSWIndex to enable serialization
///
/// HNSWIndex has complex internal structures, so we serialize it as a flat list
/// of documents and rebuild the index on load.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HNSWIndexWrapper {
    pub embedding_dim: usize,
    pub documents: Vec<Document>,
    pub config: HNSWConfigWrapper,
}

/// Serializable wrapper for HNSWConfig
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HNSWConfigWrapper {
    /// Absent in indexes written before the metric was configurable; those were all
    /// cosine, which is what `DistanceMetric::default()` yields — so they load correctly.
    #[serde(default)]
    pub metric: crate::index::hnsw::DistanceMetric,
    /// Absent from indexes persisted before this field existed; `serde(default)` gives them
    /// `Storage::F32`, which is what they were.
    #[serde(default)]
    pub storage: crate::index::hnsw::Storage,
    #[serde(default = "default_rerank_candidates")]
    pub rerank_candidates: usize,
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub ml: f32,
    #[serde(default = "default_use_heuristic")]
    pub use_heuristic: bool,
    #[serde(default)]
    pub extend_candidates: bool,
    #[serde(default = "default_keep_pruned")]
    pub keep_pruned_connections: bool,
    /// Absent from indexes persisted before this field existed; `serde(default)` gives them
    /// `None`, which is what they had.
    ///
    /// This used to be dropped on deserialize — hardcoded to `None` no matter what was
    /// written. `seed` drives `random_level()` on every `add()`, so a reloaded index assigned
    /// its nodes to *different layers* than the original: a save/load round-trip silently
    /// destroyed reproducibility for anyone who had explicitly asked for it.
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_use_heuristic() -> bool {
    true
}
fn default_keep_pruned() -> bool {
    true
}

impl From<&crate::index::HNSWConfig> for HNSWConfigWrapper {
    fn from(config: &crate::index::HNSWConfig) -> Self {
        Self {
            m: config.m,
            m0: config.m0,
            ef_construction: config.ef_construction,
            ef_search: config.ef_search,
            ml: config.ml,
            use_heuristic: config.use_heuristic,
            extend_candidates: config.extend_candidates,
            keep_pruned_connections: config.keep_pruned_connections,
            metric: config.metric,
            storage: config.storage,
            rerank_candidates: config.rerank_candidates,
            seed: config.seed,
        }
    }
}

fn default_rerank_candidates() -> usize {
    100
}

impl From<HNSWConfigWrapper> for crate::index::HNSWConfig {
    fn from(wrapper: HNSWConfigWrapper) -> Self {
        Self {
            metric: wrapper.metric,
            m: wrapper.m,
            m0: wrapper.m0,
            ef_construction: wrapper.ef_construction,
            ef_search: wrapper.ef_search,
            ml: wrapper.ml,
            use_heuristic: wrapper.use_heuristic,
            extend_candidates: wrapper.extend_candidates,
            keep_pruned_connections: wrapper.keep_pruned_connections,
            storage: wrapper.storage,
            rerank_candidates: wrapper.rerank_candidates,
            // NOT persisted by the wrapper yet — TurboQuant save/load is out of scope for the
            // current in-memory VIBE experiment. Defaulted so a reloaded config is valid; wire
            // into HNSWConfigWrapper before relying on TurboQuant across a save/load.
            turbo_bits: crate::index::HNSWConfig::default().turbo_bits,
            // Same status as `turbo_bits` directly above: TurboRabit save/load is not wired yet.
            rabit_bits: crate::index::HNSWConfig::default().rabit_bits,
            // Inert on this path regardless: `to_index` rebuilds via `add()`, which does not
            // reorder. Defaulted so the config is valid.
            reorder_for_locality: crate::index::HNSWConfig::default().reorder_for_locality,
            vamana_alpha: crate::index::HNSWConfig::default().vamana_alpha,
            seed: wrapper.seed,
            // NOT persisted, and that is deliberate rather than an oversight: `to_index`
            // rebuilds the graph by looping `add()`, which never consults `build_strategy`.
            // Persisting it would record a value that had no bearing on the index being
            // loaded. (`seed` above IS persisted — it drives `random_level()` on every
            // `add()`, so dropping it silently changed which layer each node landed on and
            // destroyed reproducibility across a save/load.)
            build_strategy: crate::index::BuildStrategy::default(),
        }
    }
}

impl HNSWIndexWrapper {
    /// Create wrapper from HNSWIndex
    pub fn from_index(index: &crate::index::HNSWIndex) -> Self {
        Self {
            embedding_dim: index.embedding_dim(),
            documents: index.get_all_documents(),
            config: HNSWConfigWrapper::from(index.config()),
        }
    }

    /// Convert wrapper to HNSWIndex
    pub fn to_index(&self) -> Result<crate::index::HNSWIndex> {
        let config: crate::index::HNSWConfig = self.config.clone().into();
        let quantized = config.storage != crate::index::Storage::F32;
        let mut index = crate::index::HNSWIndex::new(self.embedding_dim, config);

        // A quantized storage mode cannot encode a vector before it knows the data
        // distribution, so `add()` on an untrained index is an error. `new()` does not train —
        // only `build`/`build_parallel` do, and this path uses neither. So a `Storage::SQ8`
        // index could be *saved* and never *loaded*: reload used to panic, and after the
        // `train()` contract landed it returned `NotTrained` instead. Round-tripping quantized
        // storage has in fact never worked, and nothing tested it.
        //
        // The corpus we are about to insert IS the training sample, so fit the codebook from
        // it first. Skipped entirely for F32 — `train()` is a no-op there, and the clone is
        // not free.
        if quantized {
            let sample: Vec<Vec<f32>> =
                self.documents.iter().map(|d| d.embedding.clone()).collect();
            index.train(&sample)?;
        }

        for doc in &self.documents {
            index.add(doc.clone())?;
        }
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use tempfile::tempdir;

    fn create_test_document(id: &str) -> Document {
        Document {
            id: id.to_string(),
            content: format!("Test content for {}", id),
            embedding: vec![0.1, 0.2, 0.3, 0.4, 0.5],
            metadata: Some(serde_json::json!({"test": true})),
        }
    }

    fn create_test_flat_index() -> crate::index::FlatIndex {
        let mut index = crate::index::FlatIndex::new(5);
        index.add(create_test_document("doc1")).unwrap();
        index.add(create_test_document("doc2")).unwrap();
        index
    }

    fn create_test_hnsw_index() -> crate::index::HNSWIndex {
        let mut index = crate::index::HNSWIndex::with_defaults(5);
        index.add(create_test_document("doc1")).unwrap();
        index.add(create_test_document("doc2")).unwrap();
        index
    }

    #[test]
    fn test_new_storage() {
        let dir = tempdir().unwrap();
        let _storage = FileStorage::new(dir.path()).unwrap();
        assert!(dir.path().exists());
        assert!(dir.path().is_dir());
    }

    #[test]
    fn test_new_storage_with_codec() {
        let dir = tempdir().unwrap();
        let _storage = FileStorage::with_codec(dir.path(), Codec::Gzip).unwrap();
        assert!(dir.path().exists());
    }

    #[test]
    fn test_invalid_storage_path() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("file.txt");
        std::fs::write(&file_path, b"test").unwrap();

        let result = FileStorage::new(&file_path);
        assert!(result.is_err());
    }

    #[test]
    fn test_document_save_load() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let doc = create_test_document("doc1");
        let stats = storage.save_document("doc1", &doc).unwrap();

        assert!(stats.original_size > 0);
        assert_eq!(stats.codec, Codec::None);

        let loaded = storage.load_document("doc1").unwrap();
        assert_eq!(loaded.id, doc.id);
        assert_eq!(loaded.content, doc.content);
        assert_eq!(loaded.embedding, doc.embedding);
    }

    #[test]
    fn test_document_not_found() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let result = storage.load_document("nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_flat_index_persistence() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let index = create_test_flat_index();
        let wrapper = FlatIndexWrapper::from_index(&index);

        let stats = storage.save_flat_index("index1", &wrapper).unwrap();
        assert!(stats.original_size > 0);

        let loaded_wrapper = storage.load_flat_index("index1").unwrap();
        let loaded_index = loaded_wrapper.to_index().unwrap();

        assert_eq!(loaded_index.len(), index.len());
        assert_eq!(loaded_index.embedding_dim(), index.embedding_dim());
    }

    #[test]
    fn test_hnsw_index_persistence() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let index = create_test_hnsw_index();
        let wrapper = HNSWIndexWrapper::from_index(&index);

        let stats = storage.save_hnsw_index("index1", &wrapper).unwrap();
        assert!(stats.original_size > 0);

        let loaded_wrapper = storage.load_hnsw_index("index1").unwrap();
        let loaded_index = loaded_wrapper.to_index().unwrap();

        assert_eq!(loaded_index.len(), index.len());
        assert_eq!(loaded_index.embedding_dim(), index.embedding_dim());
    }

    #[test]
    fn test_atomic_write() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let path = dir.path().join("test.data");
        let data = b"test data";

        storage.write_atomic(&path, data).unwrap();

        assert!(path.exists());
        let read_data = std::fs::read(&path).unwrap();
        assert_eq!(read_data, data);

        // Verify no temp files left behind
        let has_tmp = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .any(|name| name.ends_with(".tmp"));
        assert!(!has_tmp);
    }

    #[test]
    fn concurrent_atomic_writes_to_sibling_paths_do_not_cross_contaminate() {
        let dir = tempdir().unwrap();
        let storage = Arc::new(FileStorage::new(dir.path()).unwrap());
        let data_path = dir.path().join("doc.data");
        let meta_path = dir.path().join("doc.meta");

        for _ in 0..128 {
            let barrier = Arc::new(Barrier::new(3));
            let s1 = Arc::clone(&storage);
            let b1 = Arc::clone(&barrier);
            let data_path_1 = data_path.clone();
            let t1 = thread::spawn(move || {
                b1.wait();
                s1.write_atomic(&data_path_1, b"DATA").unwrap();
            });

            let s2 = Arc::clone(&storage);
            let b2 = Arc::clone(&barrier);
            let meta_path_1 = meta_path.clone();
            let t2 = thread::spawn(move || {
                b2.wait();
                s2.write_atomic(&meta_path_1, b"META").unwrap();
            });

            barrier.wait();
            t1.join().unwrap();
            t2.join().unwrap();

            assert_eq!(std::fs::read(&data_path).unwrap(), b"DATA");
            assert_eq!(std::fs::read(&meta_path).unwrap(), b"META");
        }
    }

    #[test]
    fn test_metadata() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let doc = create_test_document("doc1");
        storage.save_document("doc1", &doc).unwrap();

        let metadata = storage.get_metadata("doc1").unwrap();
        assert_eq!(metadata.version, STORAGE_VERSION);
        assert_eq!(metadata.item_type, "document");
        assert!(metadata.created_at > 0);
        assert_eq!(metadata.created_at, metadata.updated_at);
        assert_eq!(metadata.compression, Codec::None);
        assert!(metadata.original_size > 0);
    }

    #[test]
    fn test_metadata_update() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let doc = create_test_document("doc1");
        storage.save_document("doc1", &doc).unwrap();

        let meta1 = storage.get_metadata("doc1").unwrap();

        // Wait a bit to ensure timestamp changes
        std::thread::sleep(std::time::Duration::from_millis(10));

        // Save again
        storage.save_document("doc1", &doc).unwrap();

        let meta2 = storage.get_metadata("doc1").unwrap();
        assert_eq!(meta2.created_at, meta1.created_at);
        assert!(meta2.updated_at >= meta1.updated_at);
    }

    #[test]
    fn test_list_storage() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        assert_eq!(storage.list().unwrap().len(), 0);

        storage
            .save_document("doc1", &create_test_document("doc1"))
            .unwrap();
        storage
            .save_document("doc2", &create_test_document("doc2"))
            .unwrap();
        storage
            .save_document("doc3", &create_test_document("doc3"))
            .unwrap();

        let items = storage.list().unwrap();
        assert_eq!(items.len(), 3);
        assert!(items.contains(&"doc1".to_string()));
        assert!(items.contains(&"doc2".to_string()));
        assert!(items.contains(&"doc3".to_string()));
    }

    #[test]
    fn test_delete() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        let doc = create_test_document("doc1");
        storage.save_document("doc1", &doc).unwrap();

        assert!(storage.exists("doc1"));
        assert_eq!(storage.list().unwrap().len(), 1);

        storage.delete("doc1").unwrap();

        assert!(!storage.exists("doc1"));
        assert_eq!(storage.list().unwrap().len(), 0);
    }

    #[test]
    fn test_delete_nonexistent() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        // Should not error when deleting non-existent item
        let result = storage.delete("nonexistent");
        assert!(result.is_ok());
    }

    #[test]
    fn test_clear() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        storage
            .save_document("doc1", &create_test_document("doc1"))
            .unwrap();
        storage
            .save_document("doc2", &create_test_document("doc2"))
            .unwrap();
        storage
            .save_document("doc3", &create_test_document("doc3"))
            .unwrap();

        assert_eq!(storage.list().unwrap().len(), 3);

        storage.clear().unwrap();

        assert_eq!(storage.list().unwrap().len(), 0);
    }

    #[test]
    fn test_storage_size() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        assert_eq!(storage.total_size().unwrap(), 0);

        storage
            .save_document("doc1", &create_test_document("doc1"))
            .unwrap();

        let size = storage.total_size().unwrap();
        assert!(size > 0);

        storage
            .save_document("doc2", &create_test_document("doc2"))
            .unwrap();

        let size2 = storage.total_size().unwrap();
        assert!(size2 > size);
    }

    #[test]
    fn test_compression_codecs() {
        let dir = tempdir().unwrap();

        // Test with different codecs
        #[allow(unused_mut)]
        let mut codecs = vec![Codec::None, Codec::Gzip];

        #[cfg(feature = "zstd")]
        codecs.push(Codec::Zstd);

        #[cfg(feature = "lz4")]
        codecs.push(Codec::Lz4);

        for codec in codecs {
            let storage = FileStorage::with_codec(dir.path(), codec).unwrap();
            let doc = create_test_document("doc1");

            let stats = storage.save_document("test", &doc).unwrap();
            assert!(stats.original_size > 0);

            let loaded = storage.load_document("test").unwrap();
            assert_eq!(loaded.id, doc.id);
            assert_eq!(loaded.content, doc.content);

            storage.delete("test").unwrap();
        }
    }

    #[test]
    fn test_exists() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        assert!(!storage.exists("doc1"));

        storage
            .save_document("doc1", &create_test_document("doc1"))
            .unwrap();

        assert!(storage.exists("doc1"));
        assert!(!storage.exists("doc2"));
    }

    #[test]
    fn test_flat_index_wrapper_roundtrip() {
        let index = create_test_flat_index();
        let wrapper = FlatIndexWrapper::from_index(&index);
        let restored = wrapper.to_index().unwrap();

        assert_eq!(restored.len(), index.len());
        assert_eq!(restored.embedding_dim(), index.embedding_dim());

        // Test search works
        let query = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let results = restored.search(&query, 2).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_hnsw_index_wrapper_roundtrip() {
        let index = create_test_hnsw_index();
        let wrapper = HNSWIndexWrapper::from_index(&index);
        let restored = wrapper.to_index().unwrap();

        assert_eq!(restored.len(), index.len());
        assert_eq!(restored.embedding_dim(), index.embedding_dim());

        // Test search works
        let query = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let results = restored.search(&query, 2).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn quantized_index_survives_a_save_load_roundtrip() {
        // An SQ8 index could be saved and never loaded. `to_index()` rebuilds by calling
        // `HNSWIndex::new()` (which does not fit a codebook) and then looping `add()` — which
        // for quantized storage panicked, and later returned `NotTrained`. The round-trip has
        // never worked, and the existing roundtrip test used the default F32 storage, so it
        // could not fail on this.
        //
        // Asserting `len()` and "search returns 2 results" is NOT enough here: a reload that
        // silently reinterpreted 8-bit codes as f32 would still return the right *count* of
        // results, all of them wrong.
        //
        // This used to assert the restored index returns the exact SAME top-5 IDs, in the same
        // order, as the original. That is the wrong property: `to_index()` rebuilds the graph
        // via `train()` + a loop of `add()` (`insert_node`, quantized distances mid-construction),
        // while the original was built via `build()` (exact-f32 construction). Those are two
        // legitimately different HNSW graphs, and near-tie candidates can — and did, observed
        // directly — swap order between them with no bug involved. The property that actually
        // matters, and that a genuinely broken round-trip (wrong codebook, reinterpreted bytes)
        // cannot pass, is recall against brute-force ground truth on HELD-OUT queries.
        use rand::{rngs::StdRng, RngExt, SeedableRng};

        let dim = 16;
        let mut rng = StdRng::seed_from_u64(77);
        let centers: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..dim).map(|_| rng.random::<f32>() * 10.0).collect())
            .collect();
        let base: Vec<Vec<f32>> = (0..200)
            .map(|i| {
                let c = &centers[i % 8];
                c.iter().map(|x| x + rng.random::<f32>() * 0.5).collect()
            })
            .collect();
        let queries: Vec<Vec<f32>> = (0..30)
            .map(|i| {
                let c = &centers[i % 8];
                c.iter().map(|x| x + rng.random::<f32>() * 0.5).collect()
            })
            .collect();
        let docs: Vec<Document> = base
            .iter()
            .enumerate()
            .map(|(i, v)| Document {
                id: i.to_string(),
                content: String::new(),
                embedding: v.clone(),
                metadata: None,
            })
            .collect();

        let index = crate::index::HNSWIndex::build(
            docs.iter().map(|d| d.embedding.clone()).collect(),
            crate::index::HNSWConfig {
                storage: crate::index::Storage::SQ8,
                rerank_candidates: 100,
                metric: crate::index::DistanceMetric::L2,
                ..Default::default()
            },
        );

        let wrapper = HNSWIndexWrapper::from_index(&index);
        let restored = wrapper
            .to_index()
            .expect("a quantized index must survive a save/load roundtrip");

        assert_eq!(restored.len(), index.len());
        assert_eq!(
            restored.config().storage,
            crate::index::Storage::SQ8,
            "storage mode must persist — reloading SQ8 as F32 would reinterpret 8-bit codes \
             as f32 and return garbage"
        );

        let k = 10;
        let mut total_recall = 0.0f32;
        for q in &queries {
            let mut exact: Vec<(f32, usize)> = base
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let d: f32 = v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                    (d, i)
                })
                .collect();
            exact.sort_by(|a, b| a.0.total_cmp(&b.0));
            let truth: std::collections::HashSet<usize> =
                exact.iter().take(k).map(|(_, i)| *i).collect();

            let got: std::collections::HashSet<usize> = restored
                .search(q, k)
                .expect("search")
                .into_iter()
                .filter_map(|r| r.id.parse::<usize>().ok())
                .collect();

            total_recall += truth.intersection(&got).count() as f32 / k as f32;
        }
        let recall = total_recall / queries.len() as f32;

        // Measured on this exact seed/config: 100%, stable across repeated runs (unlike the
        // exact-order assertion this replaced). The floor is set well below that for margin,
        // not at the measurement. Verified discriminating: temporarily disabling the
        // `train()` call in `to_index()` (above) makes this test fail outright — `to_index()`
        // returns `Err(NotTrained(_))`, which the `.expect()` a few lines up panics on, before
        // this assertion is ever reached.
        assert!(
            recall > 0.7,
            "restored SQ8 index recall@{k} against brute-force ground truth = {:.1}% — \
             the save/load roundtrip corrupted the codebook or the codes",
            recall * 100.0
        );
    }

    #[test]
    fn test_concurrent_writes() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        // Write same document multiple times to test atomicity
        let doc = create_test_document("doc1");

        for _ in 0..10 {
            storage.save_document("doc1", &doc).unwrap();
            let loaded = storage.load_document("doc1").unwrap();
            assert_eq!(loaded.id, doc.id);
        }
    }

    #[test]
    fn test_large_document() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();

        // Create a large document
        let mut large_doc = create_test_document("large");
        large_doc.embedding = vec![0.5; 10000];
        large_doc.content = "x".repeat(100000);

        let stats = storage.save_document("large", &large_doc).unwrap();
        assert!(stats.original_size > 100000);

        let loaded = storage.load_document("large").unwrap();
        assert_eq!(loaded.id, large_doc.id);
        assert_eq!(loaded.embedding.len(), 10000);
        assert_eq!(loaded.content.len(), 100000);
    }

    #[test]
    fn test_rejects_path_traversal_item_names() {
        let dir = tempdir().unwrap();
        let storage = FileStorage::new(dir.path()).unwrap();
        let doc = create_test_document("doc1");

        let result = storage.save_document("../outside", &doc);
        assert!(result.is_err(), "path traversal names should be rejected");
    }

    #[test]
    fn test_is_invalid_item_name_comprehensive() {
        // Valid names
        assert!(!FileStorage::is_invalid_item_name("hello"));
        assert!(!FileStorage::is_invalid_item_name("my_index"));
        assert!(!FileStorage::is_invalid_item_name("data-2024"));
        assert!(!FileStorage::is_invalid_item_name("file.txt"));

        // Empty
        assert!(FileStorage::is_invalid_item_name(""));

        // Path traversal / multi-component
        assert!(FileStorage::is_invalid_item_name(".."));
        assert!(FileStorage::is_invalid_item_name("."));
        assert!(FileStorage::is_invalid_item_name("foo/bar"));
        assert!(FileStorage::is_invalid_item_name("foo\\bar"));
        assert!(FileStorage::is_invalid_item_name("../outside"));

        // Absolute paths
        assert!(FileStorage::is_invalid_item_name("/absolute"));
        #[cfg(target_os = "windows")]
        assert!(FileStorage::is_invalid_item_name("C:\\Windows\\System32"));

        // Null bytes
        assert!(FileStorage::is_invalid_item_name("hello\0world"));
        assert!(FileStorage::is_invalid_item_name("\0"));

        // Windows reserved device names (case-insensitive)
        assert!(FileStorage::is_invalid_item_name("CON"));
        assert!(FileStorage::is_invalid_item_name("con"));
        assert!(FileStorage::is_invalid_item_name("Con"));
        assert!(FileStorage::is_invalid_item_name("PRN"));
        assert!(FileStorage::is_invalid_item_name("AUX"));
        assert!(FileStorage::is_invalid_item_name("NUL"));
        assert!(FileStorage::is_invalid_item_name("nul"));
        assert!(FileStorage::is_invalid_item_name("COM1"));
        assert!(FileStorage::is_invalid_item_name("com1"));
        assert!(FileStorage::is_invalid_item_name("COM9"));
        assert!(FileStorage::is_invalid_item_name("LPT1"));
        assert!(FileStorage::is_invalid_item_name("lpt1"));
        assert!(FileStorage::is_invalid_item_name("LPT9"));

        // Reserved names with extension (stem is still reserved)
        assert!(FileStorage::is_invalid_item_name("CON.txt"));
        assert!(FileStorage::is_invalid_item_name("NUL.tar.gz"));
        assert!(FileStorage::is_invalid_item_name("com1.data"));
        assert!(FileStorage::is_invalid_item_name("lpt3.log"));
    }
}
