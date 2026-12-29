use std::fmt;

#[derive(Debug)]
pub enum AppError {
    Io(std::io::Error),
    Config(String),
    Format(String),
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    InvalidInput(String),
    Cuda(String),
}

pub type Result<T> = std::result::Result<T, AppError>;

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::Io(err) => write!(f, "io error: {err}"),
            AppError::Config(msg) => write!(f, "config error: {msg}"),
            AppError::Format(msg) => write!(f, "format error: {msg}"),
            AppError::ShapeMismatch {
                name,
                expected,
                got,
            } => write!(
                f,
                "shape mismatch for {name}: expected {expected:?}, got {got:?}"
            ),
            AppError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            AppError::Cuda(msg) => write!(f, "cuda error: {msg}"),
        }
    }
}

impl std::error::Error for AppError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AppError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for AppError {
    fn from(err: std::io::Error) -> Self {
        AppError::Io(err)
    }
}
