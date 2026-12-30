//! Puts framework's robots (`framework::robots`) into the Python package, beside robots-gym's own, and
//! a `.gitignore` there that names them. Only for the Python extension: a program that uses the library gets
//! nothing written into its copy of this repository.

use std::fs;
use std::path::Path;

fn main() {
    if std::env::var_os("CARGO_FEATURE_PYTHON").is_none() {
        return;
    }
    let from = std::env::var("DEP_FRAMEWORK_ROBOTS")
        .expect("framework with `robots` (DEP_FRAMEWORK_ROBOTS) is needed");
    let to = Path::new(env!("CARGO_MANIFEST_DIR")).join("../src/robots_gym/robots");
    println!("cargo::rerun-if-changed={from}");
    let mut written = vec!["/.gitignore".to_string()];
    copy(Path::new(&from), &to, "", &mut written);
    write(
        &to.join(".gitignore"),
        (written.join("\n") + "\n").as_bytes(),
    );
}

fn copy(from: &Path, to: &Path, prefix: &str, written: &mut Vec<String>) {
    fs::create_dir_all(to).unwrap();
    let mut paths: Vec<_> = fs::read_dir(from)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().unwrap().to_str().unwrap();
        if path.is_dir() {
            copy(&path, &to.join(name), &format!("{prefix}{name}/"), written);
        } else {
            write(&to.join(name), &fs::read(&path).unwrap());
            written.push(format!("/{prefix}{name}"));
        }
    }
}

fn write(file: &Path, bytes: &[u8]) {
    println!("cargo::rerun-if-changed={}", file.display());
    if fs::read(file).ok().as_deref() != Some(bytes) {
        fs::write(file, bytes).unwrap();
    }
}
