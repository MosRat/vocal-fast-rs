use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::PathBuf,
};

use crate::{RoutingError, RoutingResult, banana_aux_recipe, types::Backup};

pub(crate) struct Journal(pub PathBuf);

impl Journal {
    pub(crate) fn path(&self) -> PathBuf {
        self.0.join("voicemeeter-active.json")
    }

    pub(crate) fn read(&self) -> RoutingResult<Option<Backup>> {
        let file = match fs::File::open(self.path()) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut bytes = Vec::new();
        file.take(65_537).read_to_end(&mut bytes)?;
        if bytes.len() > 65_536 {
            return Err(RoutingError::InvalidBackup("file exceeds 64 KiB".into()));
        }
        let backup: Backup = serde_json::from_slice(&bytes)
            .map_err(|e| RoutingError::InvalidBackup(e.to_string()))?;
        let recipe = banana_aux_recipe(&backup.request);
        if !(backup.schema_version == 1 || backup.schema_version == 2)
            || backup.edition != 2
            || backup.changes.len() != recipe.len()
            || backup.changes.iter().zip(&recipe).any(|(c, (p, after))| {
                c.parameter != *p || c.after != *after || !valid_value(p, c.before)
            })
        {
            return Err(RoutingError::InvalidBackup(
                "schema or parameter allowlist mismatch".into(),
            ));
        }
        if backup.schema_version >= 2
            && (backup
                .a1_after
                .as_ref()
                .is_some_and(|device| !device.is_valid())
                || backup
                    .a1_before
                    .as_ref()
                    .is_some_and(|device| !device.is_valid()))
        {
            return Err(RoutingError::InvalidBackup(
                "invalid A1 output descriptor".into(),
            ));
        }
        Ok(Some(backup))
    }

    pub(crate) fn write(&self, backup: &Backup) -> RoutingResult<()> {
        fs::create_dir_all(&self.0)?;
        let bytes =
            serde_json::to_vec_pretty(backup).map_err(|e| RoutingError::Storage(e.to_string()))?;
        // Flush before atomically publishing. Partial writes cannot be restored.
        let temporary = self.0.join("voicemeeter-active.pending");
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(temporary, self.path())?;
        Ok(())
    }

    pub(crate) fn remove(&self) -> RoutingResult<()> {
        fs::remove_file(self.path())?;
        Ok(())
    }
}

pub(crate) fn valid_value(parameter: &str, value: f32) -> bool {
    value.is_finite()
        && if parameter.ends_with(".Gain") {
            (-60.0..=12.0).contains(&value)
        } else {
            value == 0.0 || value == 1.0
        }
}
