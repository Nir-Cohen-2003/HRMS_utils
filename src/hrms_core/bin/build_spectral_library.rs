fn main() {
    if let Err(error) = hrms_core::library::cli::run(std::env::args().skip(1)) {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}
