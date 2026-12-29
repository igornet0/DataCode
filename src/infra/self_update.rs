//! Самообновление: `datacode --update-version` (последний релиз GitHub → замена бинарников).

use crate::dcmodule::extract_zip_bytes;
use flate2::read::GzDecoder;
use std::fs::{self, File};
use std::io::copy;
use std::path::{Path, PathBuf};

const ASSET_PREFIX: &str = "data-code-";
const BINS: &[&str] = &["datacode", "dpm", "datacode-server"];

/// Запуск `datacode --update-version`.
/// Запуск `datacode --update-version`.
pub fn run() -> Result<(), String> {
    let api_url = github_releases_latest_url()?;
    eprintln!("Проверка обновлений: {api_url}");

    let current = semver::Version::parse(env!("CARGO_PKG_VERSION"))
        .map_err(|e| format!("CARGO_PKG_VERSION: {e}"))?;

    let body = github_get(&api_url)?;

    let release: serde_json::Value = serde_json::from_str(&body)
        .map_err(|e| format!("Ожидаем JSON от GitHub: {e}"))?;

    let tag = release
        .get("tag_name")
        .and_then(|t| t.as_str())
        .ok_or("В ответе GitHub нет tag_name")?;

    let rel_ver = tag.strip_prefix('v').unwrap_or(tag);

    let tag_ver = semver::Version::parse(rel_ver)
        .map_err(|e| format!("Версия релиза: {e}"))?;

    if tag_ver <= current {
        println!(
            "Уже установлена актуальная или более новая версия: {current} (релиз: {rel_ver})"
        );
        return Ok(());
    }

    println!("Доступно обновление: {current} -> {rel_ver}");

    let (os_key, arch_key) = runtime_artifact_keys()?;

    let ext = if cfg!(target_os = "windows") {
        "zip"
    } else {
        "tar.gz"
    };

    let want_name = artifact_name(rel_ver, os_key, arch_key, ext);

    let url = find_asset_url(&release, &want_name).ok_or_else(|| {
        format!(
            "В релизе v{rel_ver} нет ассета «{want_name}». \
             Соберите релиз через GitHub Actions (workflow Release) \
             или скачайте архив вручную: {}/releases",
            env!("CARGO_PKG_REPOSITORY")
        )
    })?;

    let install_dir = install_dir_from_current_exe()?;

    eprintln!("Каталог установки: {}", install_dir.display());

    let temp = std::env::temp_dir().join(format!("dc-up-{}", now_ms()));

    fs::create_dir_all(&temp).map_err(|e| e.to_string())?;

    let arch_path = temp.join(format!("download.{ext}"));

    download_to_file(&url, &arch_path)?;

    let extracted = temp.join("out");

    fs::create_dir_all(&extracted).map_err(|e| e.to_string())?;

    if ext == "zip" {
        let bytes = fs::read(&arch_path).map_err(|e| e.to_string())?;
        extract_zip_bytes(&bytes, &extracted)?;
    } else {
        extract_tgz(&arch_path, &extracted)?;
    }

    let bin_in = resolve_bin_dir(&extracted)?;

    let this_exe = std::env::current_exe().map_err(|e| e.to_string())?;

    let updating_self = same_path(
        &this_exe,
        &install_dir.join(exe_name("datacode")),
    )?;

    for &base in BINS {
        let from = bin_in.join(exe_name(base));

        if !from.is_file() {
            return Err(format!("В архиве нет: {}", from.display()));
        }

        let to = install_dir.join(exe_name(base));

        install_binary_for_update(
            &from,
            &to,
            &this_exe,
            base,
        )?;
    }

    let _ = fs::remove_dir_all(&temp);

    if updating_self {
        println!(
            "Готово. DataCode {rel_ver}. Новая версия установлена в {}. \
             Запустите `datacode` снова.",
            install_dir.display()
        );
    } else {
        println!("Готово. DataCode {rel_ver}.");
    }

    Ok(())
}

#[cfg(unix)]
fn install_binary_for_update(
    from: &Path,
    to: &Path,
    _this_exe: &Path,
    _base: &str,
) -> Result<(), String> {
    install_binary_unix(from, to)
}

#[cfg(windows)]
fn install_binary_for_update(
    from: &Path,
    to: &Path,
    this_exe: &Path,
    base: &str,
) -> Result<(), String> {
    if same_path(this_exe, to)? {
        let staging = to
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("{base}.new.exe"));

        fs::copy(from, &staging).map_err(|e| {
            format!(
                "Копирование {} -> {}: {e}",
                from.display(),
                staging.display()
            )
        })?;

        win_schedule_replace(&staging, to)?;

        eprintln!(
            "{} обновлён после перезапуска процесса.",
            to.display()
        );

        Ok(())
    } else {
        install_binary_windows(from, to)
    }
}

fn github_releases_latest_url() -> Result<String, String> {
    let slug = github_repo_slug(env!("CARGO_PKG_REPOSITORY"))?;
    Ok(format!("https://api.github.com/repos/{slug}/releases/latest"))
}

fn github_repo_slug(repository: &str) -> Result<String, String> {
    let s = repository.trim().trim_end_matches('/').trim_end_matches(".git");
    let slug = s
        .strip_prefix("https://github.com/")
        .or_else(|| s.strip_prefix("http://github.com/"))
        .unwrap_or(s);
    if slug.is_empty() || !slug.contains('/') {
        return Err(format!(
            "CARGO_PKG_REPOSITORY не похож на GitHub URL: {repository}"
        ));
    }
    Ok(slug.to_string())
}

fn github_get(url: &str) -> Result<String, String> {
    let agent = format!("DataCode/{}", env!("CARGO_PKG_VERSION"));
    let mut req = ureq::get(url)
        .set("User-Agent", &agent)
        .set("Accept", "application/vnd.github+json");
    if let Ok(token) = std::env::var("DATACODE_GITHUB_TOKEN")
        .or_else(|_| std::env::var("GITHUB_TOKEN"))
    {
        let auth = format!("Bearer {token}");
        req = req.set("Authorization", &auth);
    }
    req.call()
        .map_err(|e| format!("запрос к GitHub: {e}"))?
        .into_string()
        .map_err(|e| e.to_string())
}

fn artifact_name(version: &str, os_key: &str, arch_key: &str, ext: &str) -> String {
    format!("{ASSET_PREFIX}{version}-{os_key}-{arch_key}.{ext}")
}

fn now_ms() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn runtime_artifact_keys() -> Result<(&'static str, &'static str), String> {
    use std::env::consts::{ARCH, OS};
    match (OS, ARCH) {
        ("linux", "x86_64") => Ok(("linux", "amd64")),
        ("linux", "aarch64") => Ok(("linux", "arm64")),
        ("macos", "x86_64") => Ok(("macos", "amd64")),
        ("macos", "aarch64") => Ok(("macos", "arm64")),
        ("windows", "x86_64") => Ok(("windows", "amd64")),
        ("windows", "aarch64") => Ok(("windows", "arm64")),
        _ => Err(format!(
            "Самообновление: неподдерживаемая плата: {OS} {ARCH}. Скачайте архив вручную с GitHub."
        )),
    }
}

fn find_asset_url(v: &serde_json::Value, name: &str) -> Option<String> {
    v.get("assets")
        .and_then(|a| a.as_array())?
        .iter()
        .find_map(|a| {
            if a.get("name").and_then(|n| n.as_str()) == Some(name) {
                a.get("browser_download_url")
                    .and_then(|u| u.as_str())
                    .map(String::from)
            } else {
                None
            }
        })
}

fn install_dir_from_current_exe() -> Result<PathBuf, String> {
    let p = std::env::current_exe().map_err(|e| e.to_string())?;
    p.parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "невозможно определить каталог бинарника".to_string())
}

fn download_to_file(url: &str, to: &Path) -> Result<(), String> {
    eprintln!("Скачивание {url}…");
    let agent = format!("DataCode/{}", env!("CARGO_PKG_VERSION"));
    let mut req = ureq::get(url)
        .set("User-Agent", &agent)
        .set("Accept", "application/octet-stream");
    if let Ok(token) = std::env::var("DATACODE_GITHUB_TOKEN")
        .or_else(|_| std::env::var("GITHUB_TOKEN"))
    {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    let r = req
        .call()
        .map_err(|e| format!("скачивание: {e}"))?;
    if r.status() != 200 {
        return Err(format!("HTTP {} при скачивании", r.status()));
    }
    let mut w = File::create(to).map_err(|e| e.to_string())?;
    let mut reader = r.into_reader();
    copy(&mut reader, &mut w).map_err(|e| e.to_string())?;
    Ok(())
}

fn extract_tgz(path: &Path, out: &Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let dec = GzDecoder::new(file);
    let mut archive = tar::Archive::new(dec);
    archive.unpack(out).map_err(|e| format!("распаковка tar.gz: {e}"))?;
    Ok(())
}

/// `data-code-VERSION/bin/` или плоский `bin/` после распаковки релиза.
fn resolve_bin_dir(extracted: &Path) -> Result<PathBuf, String> {
    if extracted.join("bin").is_dir() {
        return Ok(extracted.join("bin"));
    }
    first_level_with_bin(extracted)
}

fn first_level_with_bin(extracted: &Path) -> Result<PathBuf, String> {
    let r = fs::read_dir(extracted).map_err(|e| e.to_string())?;
    for e in r.filter_map(|e| e.ok()) {
        if e.file_type().map_err(|e| e.to_string())?.is_dir() {
            let b = e.path().join("bin");
            if b.is_dir() {
                return Ok(b);
            }
        }
    }
    Err("В архиве нет каталога bin/ (ожидается структура релиза data-code-VERSION/bin/)".to_string())
}

fn exe_name(base: &str) -> String {
    if cfg!(target_os = "windows") {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

fn staging_path_for(to: &Path) -> PathBuf {
    let parent = to.parent().unwrap_or_else(|| Path::new("."));
    let name = to.file_name().unwrap_or_default();
    parent.join(format!("{}.datacode-update.new", name.to_string_lossy()))
}

/// Linux/macOS: нельзя перезаписывать запущенный exe (`Text file busy`).
/// Пишем во временный файл в том же каталоге и делаем `rename` — так можно обновить даже себя под `sudo`.
#[cfg(unix)]
fn install_binary_unix(from: &Path, to: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;

    let staging = staging_path_for(to);
    let _ = fs::remove_file(&staging);
    fs::copy(from, &staging).map_err(|e| {
        format!(
            "копирование {} -> {}: {e}",
            from.display(),
            staging.display()
        )
    })?;
    let mut perms = fs::metadata(&staging).map_err(|e| e.to_string())?.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&staging, perms).map_err(|e| e.to_string())?;
    fs::rename(&staging, to).map_err(|e| {
        let _ = fs::remove_file(&staging);
        format!(
            "замена {}: {e} (нужны права на запись каталога; для /usr/local/bin используйте: sudo datacode --update-version)",
            to.display()
        )
    })?;
    eprintln!("Обновлено: {}", to.display());
    Ok(())
}

#[cfg(windows)]
fn install_binary_windows(from: &Path, to: &Path) -> Result<(), String> {
    fs::copy(from, to).map_err(|e| {
        format!(
            "копирование {} -> {}: {e}",
            from.display(),
            to.display()
        )
    })?;
    eprintln!("Обновлено: {}", to.display());
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> Result<bool, String> {
    let a = fs::canonicalize(a).map_err(|e| e.to_string())?;
    let b = fs::canonicalize(b).map_err(|e| e.to_string())?;
    Ok(a == b)
}

/// Windows: `datacode.exe` в памяти держит файл; замена после задержки (когда этот процесс выйдет).
#[cfg(windows)]
fn win_schedule_replace(staging: &Path, final_dst: &Path) -> Result<(), String> {
    let st = staging.to_str().ok_or("UTF-8: staging")?;
    let de = final_dst.to_str().ok_or("UTF-8: final")?;
    let ps = format!(
        "Start-Sleep -Seconds 2; Copy-Item -LiteralPath '{}' -Destination '{}' -Force; Remove-Item -LiteralPath '{}' -ErrorAction SilentlyContinue",
        st.replace('\'', "''"),
        de.replace('\'', "''"),
        st.replace('\'', "''")
    );
    std::process::Command::new("powershell")
        .args(["-NoProfile", "-WindowStyle", "Hidden", "-Command", &ps])
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(not(windows))]
#[allow(dead_code)]
fn win_schedule_replace(_staging: &Path, _final_dst: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn github_repo_slug_from_cargo_repository() {
        let slug = github_repo_slug(env!("CARGO_PKG_REPOSITORY")).expect("slug");
        assert_eq!(slug, "igornet0/DataCode");
        assert_eq!(
            github_repo_slug("https://github.com/foo/bar.git").unwrap(),
            "foo/bar"
        );
    }

    #[test]
    fn artifact_name_matches_release_workflow() {
        assert_eq!(
            artifact_name("2.6.0", "macos", "arm64", "tar.gz"),
            "data-code-2.6.0-macos-arm64.tar.gz"
        );
        assert_eq!(
            artifact_name("2.6.0", "windows", "amd64", "zip"),
            "data-code-2.6.0-windows-amd64.zip"
        );
    }

    #[test]
    fn resolve_bin_dir_nested_layout() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        let bin = root.join("data-code-9.9.9").join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("datacode"), b"").unwrap();
        let got = resolve_bin_dir(root).unwrap();
        assert_eq!(got, root.join("data-code-9.9.9").join("bin"));
    }

    #[test]
    fn staging_path_is_beside_destination() {
        let to = Path::new("/usr/local/bin/datacode");
        assert_eq!(
            staging_path_for(to),
            PathBuf::from("/usr/local/bin/datacode.datacode-update.new")
        );
    }

    #[test]
    fn extract_tgz_roundtrip() {
        let pack = TempDir::new().unwrap();
        let bundle = pack.path().join("data-code-0.0.1");
        let bin = bundle.join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("datacode"), b"fake").unwrap();

        let tarball = pack.path().join("test.tar.gz");
        {
            let file = File::create(&tarball).unwrap();
            let enc = flate2::write::GzEncoder::new(file, flate2::Compression::default());
            let mut tar = tar::Builder::new(enc);
            tar.append_dir_all("data-code-0.0.1", &bundle).unwrap();
            tar.finish().unwrap();
        }

        let out = TempDir::new().unwrap();
        extract_tgz(&tarball, out.path()).unwrap();
        let resolved = resolve_bin_dir(out.path()).unwrap();
        assert!(resolved.join("datacode").is_file());
    }
}