/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: pgpass.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Password lookup in the PostgreSQL password file (`.pgpass`).
//!
//! The `postgres` crate does not read the password file, so this module reproduces the
//! behaviour of libpq: the file is `$PGPASSFILE` or `~/.pgpass` (`%APPDATA%\postgresql\pgpass.conf`
//! on Windows), each line has the format `hostname:port:database:username:password`, `*` matches
//! any value, and `\` escapes `:` and `\`. The first matching line is used. On Unix the file is
//! ignored if it is readable by the group or by others.

use std::path::{Path, PathBuf};

use postgres::Config;
use postgres::config::Host;

/// The default PostgreSQL port.
const DEFAULT_PORT: u16 = 5432;

/// The Unix socket directories that libpq matches as `localhost`.
#[cfg(unix)]
const DEFAULT_SOCKET_DIRS: &[&str] = &["/tmp", "/var/run/postgresql", "/run/postgresql"];

/// Returns the path to the password file, if it can be determined.
pub fn pgpass_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("PGPASSFILE").filter(|path| !path.is_empty()) {
        return Some(PathBuf::from(path));
    }

    #[cfg(windows)]
    {
        std::env::var_os("APPDATA").map(|appdata| {
            PathBuf::from(appdata)
                .join("postgresql")
                .join("pgpass.conf")
        })
    }

    #[cfg(not(windows))]
    {
        std::env::home_dir().map(|home| home.join(".pgpass"))
    }
}

/// Returns the password for a connection configuration from the password file, if there is a
/// matching entry. Only the first host and port of the configuration are used.
pub fn find_password(config: &Config) -> Option<String> {
    find_password_in(&pgpass_path()?, config)
}

/// Same as [`find_password`] but reading the password file at `path`.
pub fn find_password_in(path: &Path, config: &Config) -> Option<String> {
    let metadata = std::fs::metadata(path).ok()?;
    if !metadata.is_file() {
        log::warn!(
            "Password file {} is not a plain file; ignoring it.",
            path.display()
        );
        return None;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            log::warn!(
                "Password file {} has group or world access; permissions should be u=rw (0600) \
                 or less. Ignoring it.",
                path.display()
            );
            return None;
        }
    }

    let contents = std::fs::read_to_string(path).ok()?;

    let host = config_host(config);
    let port = config
        .get_ports()
        .first()
        .copied()
        .unwrap_or(DEFAULT_PORT)
        .to_string();
    let user = match config.get_user() {
        Some(user) => user.to_string(),
        None => whoami::username().ok()?,
    };
    let dbname = config.get_dbname().unwrap_or(&user);

    lookup_password(&contents, &host, &port, dbname, &user)
}

/// Returns the host name used to match entries in the password file.
fn config_host(config: &Config) -> String {
    match config.get_hosts().first() {
        Some(Host::Tcp(host)) if !host.is_empty() => host.clone(),
        #[cfg(unix)]
        Some(Host::Unix(path)) => {
            if DEFAULT_SOCKET_DIRS.iter().any(|dir| path == Path::new(dir)) {
                "localhost".to_string()
            } else {
                path.to_string_lossy().into_owned()
            }
        }
        _ => match config.get_hostaddrs().first() {
            Some(addr) => addr.to_string(),
            None => "localhost".to_string(),
        },
    }
}

/// Returns the password of the first entry in the contents of a password file that matches the
/// host, port, database, and user.
pub fn lookup_password(
    contents: &str,
    host: &str,
    port: &str,
    dbname: &str,
    user: &str,
) -> Option<String> {
    contents.lines().find_map(|line| {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            return None;
        }

        let (fields, password) = parse_line(line)?;
        let matches = fields
            .iter()
            .zip([host, port, dbname, user])
            .all(|(field, value)| field.matches(value));

        matches.then_some(password)
    })
}

/// A field of a password file entry.
#[derive(Debug, PartialEq)]
enum Field {
    /// An unescaped `*`, which matches any value.
    Wildcard,
    /// A literal value, with the escapes removed.
    Value(String),
}

impl Field {
    fn matches(&self, value: &str) -> bool {
        match self {
            Field::Wildcard => true,
            Field::Value(field) => field == value,
        }
    }
}

/// Parses a line of the password file into its four match fields and the password. Returns
/// `None` if the line does not have five fields.
fn parse_line(line: &str) -> Option<([Field; 4], String)> {
    let mut fields = Vec::with_capacity(4);
    let mut chars = line.chars();

    while fields.len() < 4 {
        let mut value = String::new();
        let mut escaped = false;
        let mut terminated = false;

        while let Some(char) = chars.next() {
            match char {
                '\\' => {
                    escaped = true;
                    value.push(chars.next()?);
                }
                ':' => {
                    terminated = true;
                    break;
                }
                char => value.push(char),
            }
        }

        if !terminated {
            return None;
        }

        fields.push(if value == "*" && !escaped {
            Field::Wildcard
        } else {
            Field::Value(value)
        });
    }

    // The password is the rest of the line, with the escapes removed.
    let mut password = String::new();
    while let Some(char) = chars.next() {
        match char {
            '\\' => password.extend(chars.next()),
            char => password.push(char),
        }
    }

    Some((fields.try_into().ok()?, password))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PGPASS: &str = "\
# A comment
db1:5432:sdss5db:sdss:secret1
*:5433:*:sdss:secret2
db\\:3:*:*:*:pass\\:with\\\\colon
incomplete:5432:sdss5db
*:*:*:*:fallback
";

    #[test]
    fn test_lookup_password() {
        assert_eq!(
            lookup_password(PGPASS, "db1", "5432", "sdss5db", "sdss").as_deref(),
            Some("secret1")
        );
        assert_eq!(
            lookup_password(PGPASS, "db2", "5433", "other", "sdss").as_deref(),
            Some("secret2")
        );
        assert_eq!(
            lookup_password(PGPASS, "db:3", "5432", "sdss5db", "sdss").as_deref(),
            Some("pass:with\\colon")
        );
        assert_eq!(
            lookup_password(PGPASS, "db1", "5432", "sdss5db", "other").as_deref(),
            Some("fallback")
        );
        assert_eq!(
            lookup_password("db1:5432:sdss5db:sdss:secret1", "db1", "5432", "x", "sdss"),
            None
        );
    }

    #[test]
    fn test_parse_line_escaped_wildcard() {
        let (fields, password) = parse_line("\\*:5432:db:user:pw").unwrap();
        assert_eq!(fields[0], Field::Value("*".to_string()));
        assert_eq!(password, "pw");
        assert!(!fields[0].matches("db1"));
        assert!(parse_line("a:b:c:d").is_none());
    }

    #[test]
    fn test_find_password_in() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pgpass");
        std::fs::write(&path, PGPASS).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        let config: Config = "postgresql://sdss@db1/sdss5db".parse().unwrap();
        assert_eq!(find_password_in(&path, &config).as_deref(), Some("secret1"));

        let config: Config = "postgresql://sdss@db2:5433/sdss5db".parse().unwrap();
        assert_eq!(find_password_in(&path, &config).as_deref(), Some("secret2"));

        // The database defaults to the user name.
        let config: Config = "postgresql://other@db1".parse().unwrap();
        assert_eq!(
            find_password_in(&path, &config).as_deref(),
            Some("fallback")
        );

        // Files readable by others are ignored.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let config: Config = "postgresql://sdss@db1/sdss5db".parse().unwrap();
            assert_eq!(find_password_in(&path, &config), None);
        }

        assert_eq!(find_password_in(&dir.path().join("missing"), &config), None);
    }

    #[cfg(unix)]
    #[test]
    fn test_config_host_unix_socket() {
        let config: Config = "host=/var/run/postgresql user=sdss".parse().unwrap();
        assert_eq!(config_host(&config), "localhost");

        let config: Config = "host=/custom/dir user=sdss".parse().unwrap();
        assert_eq!(config_host(&config), "/custom/dir");
    }
}
