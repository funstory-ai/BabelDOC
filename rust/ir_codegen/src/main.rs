use std::{env, error::Error, fs, io, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let (Some(input), Some(output), None) = (args.next(), args.next(), args.next()) else {
        return Err(
            io::Error::other("usage: babeldoc-ir-codegen <schema.dsl.rs> <generated.rs>").into(),
        );
    };
    let input = PathBuf::from(input);
    let source = fs::read_to_string(&input)?;
    let generated = babeldoc_ir_codegen::generate(&source)
        .map_err(|error| io::Error::other(format!("{}: {error}", input.display())))?;
    fs::write(output, generated)?;
    Ok(())
}
