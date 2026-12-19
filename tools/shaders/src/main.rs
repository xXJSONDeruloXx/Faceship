//! Compiles `crates/render/shaders/*.wgsl` to SPIR-V next to the source.
//!
//! The renderer embeds the compiled `.spv`, so building the game needs no shader compiler.
//! Run `cargo run -p sb4-shaders` after editing a shader; `cargo test -p sb4-shaders` fails
//! while a compiled shader is out of date.
//!
//! A shader can be made of more than one file, read one after the other, with names defined:
//! lines between `//#if NAME` (or `//#if !NAME`) and `//#else` or `//#endif` are kept only
//! where the name is defined (or is not). The path tracer is the uber shader's own GX code so
//! made again for a compute shader (`PATHTRACE`), followed by its own file.
//!
//! A shader's own directive, a comment line too: `//#fuse` lets the driver fuse float
//! multiplications and additions (see `specialisation_constants`).

use std::path::{Path, PathBuf};

pub fn shader_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/render/shaders")
}

/// A compiled shader: the WGSL files it is read from, in order, the names defined for them, and
/// the SPIR-V file it is compiled to.
pub struct Shader {
    pub sources: Vec<PathBuf>,
    pub defines: &'static [&'static str],
    pub spv: PathBuf,
    pub entry: Option<(&'static str, naga::ShaderStage)>,
}

impl Shader {
    /// The WGSL compiled: the files one after the other, with the lines their names leave out
    /// blank (so that a line number in the first file is still its own).
    pub fn source(&self) -> Result<String, String> {
        let mut all = String::new();
        for path in &self.sources {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            all += &preprocess(&text, self.defines).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(all)
    }
}

/// The shaders.
pub fn shaders() -> Vec<Shader> {
    let dir = shader_dir();
    let mut list: Vec<Shader> = ["uber", "copy", "overlay", "egui", "present", "moved", "denoise"]
        .iter()
        .map(|name| Shader { sources: vec![dir.join(format!("{name}.wgsl"))], defines: &[], spv: dir.join(format!("{name}.spv")), entry: None })
        .collect();
    list.push(Shader { sources: vec![dir.join("uber.wgsl"), dir.join("pathtrace.wgsl")], defines: &["PATHTRACE"], spv: dir.join("pathtrace.spv"), entry: None });
    // Some Android drivers reject the combined copy module; compile the same WGSL one stage at a time.
    for (name, stage) in [
        ("vs_copy", naga::ShaderStage::Vertex),
        ("fs_copy_color", naga::ShaderStage::Fragment),
        ("fs_copy_depth", naga::ShaderStage::Fragment),
        ("fs_show", naga::ShaderStage::Fragment),
        ("fs_read", naga::ShaderStage::Fragment),
    ] {
        list.push(Shader {
            sources: vec![dir.join("copy.wgsl")],
            defines: &[],
            spv: dir.join(format!("android-copy-{name}.spv")),
            entry: Some((name, stage)),
        });
    }
    list
}

/// `text` with the lines `defines` leave out blank (see the module's doc).
pub fn preprocess(text: &str, defines: &[&str]) -> Result<String, String> {
    // For each `//#if` open: whether its lines are kept, and whether the lines around it are.
    let mut open: Vec<(bool, bool)> = Vec::new();
    let mut out = String::with_capacity(text.len());
    for (n, line) in text.split_inclusive('\n').enumerate() {
        let directive = line.trim();
        let keeping = open.last().is_none_or(|&(kept, _)| kept);
        if let Some(name) = directive.strip_prefix("//#if ") {
            let name = name.trim();
            let wanted = match name.strip_prefix('!') {
                Some(name) => !defines.contains(&name),
                None => defines.contains(&name),
            };
            open.push((keeping && wanted, keeping));
        } else if directive == "//#else" {
            let Some((kept, outer)) = open.pop() else { return Err(format!("line {}: //#else without //#if", n + 1)) };
            open.push((outer && !kept, outer));
        } else if directive == "//#endif" {
            if open.pop().is_none() {
                return Err(format!("line {}: //#endif without //#if", n + 1));
            }
        } else if keeping {
            out += line;
            continue;
        }
        out += if line.ends_with("\r\n") { "\r\n" } else if line.ends_with('\n') { "\n" } else { "" };
    }
    if !open.is_empty() {
        return Err("an //#if is not closed".into());
    }
    Ok(out)
}

fn compile(source: &str, entry: Option<(&str, naga::ShaderStage)>) -> Result<Vec<u8>, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    // (The shader's own directive, see the module's doc.)
    let fused = source.lines().any(|l| l.trim() == "//#fuse");
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        // No automatic y flip: the shader writes Vulkan clip space itself.
        flags: naga::back::spv::WriterFlags::FORCE_POINT_SIZE | naga::back::spv::WriterFlags::LABEL_VARYINGS,
        // Use the group/binding numbers written in the shader.
        fake_missing_bindings: true,
        ..Default::default()
    };
    let pipeline = entry.map(|(name, stage)| naga::back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: name.into(),
    });
    let words = naga::back::spv::write_vec(&module, &info, &options, pipeline.as_ref()).map_err(|e| e.to_string())?;
    let words = array_sample_mask(words);
    let words = indexing_capabilities(words);
    let words = specialisation_constants(words, fused)?;
    Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Declares what indexing arrays of textures, samplers and storage buffers by a value that
/// changes from one invocation to the next takes (the path tracer's bindless textures and
/// geometry buffers). naga decorates such an index as non-uniform but declares only that much.
fn indexing_capabilities(words: Vec<u32>) -> Vec<u32> {
    const CAPABILITY: u32 = 17;
    // ShaderNonUniform; SampledImageArrayDynamicIndexing, StorageBufferArrayDynamicIndexing,
    // SampledImageArrayNonUniformIndexing, StorageBufferArrayNonUniformIndexing.
    const NON_UNIFORM: u32 = 5301;
    const ADDED: [u32; 4] = [29, 30, 5307, 5308];
    let mut at = 5;
    let mut found = false;
    while at < words.len() && words[at] & 0xFFFF == CAPABILITY {
        found |= words[at + 1] == NON_UNIFORM;
        at += (words[at] >> 16) as usize;
    }
    if !found {
        return words;
    }
    let mut out = words[..at].to_vec();
    for cap in ADDED {
        out.extend([2 << 16 | CAPABILITY, cap]);
    }
    out.extend(&words[at..]);
    out
}

/// Makes a sample mask output the array of one word Vulkan requires. naga writes it as a plain
/// word, which is not valid, and AMD's driver crashes on it.
fn array_sample_mask(words: Vec<u32>) -> Vec<u32> {
    const CONSTANT: u32 = 43;
    const TYPE_INT: u32 = 21;
    const TYPE_ARRAY: u32 = 28;
    const TYPE_POINTER: u32 = 32;
    const VARIABLE: u32 = 59;
    const STORE: u32 = 62;
    const ACCESS_CHAIN: u32 = 65;
    const DECORATE: u32 = 71;
    const BUILT_IN: u32 = 11;
    const SAMPLE_MASK: u32 = 20;
    const OUTPUT: u32 = 3;
    const HEADER: usize = 5;
    const BOUND: usize = 3;

    let instructions = |words: &[u32]| {
        let mut all = Vec::new();
        let mut at = HEADER;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            all.push((words[at] & 0xFFFF, words[at..at + len].to_vec()));
            at += len;
        }
        all
    };
    let all = instructions(&words);
    let masks: Vec<u32> = all
        .iter()
        .filter(|(op, i)| *op == DECORATE && i[2] == BUILT_IN && i[3] == SAMPLE_MASK)
        .map(|(_, i)| i[1])
        .filter(|id| all.iter().any(|(op, i)| *op == VARIABLE && i[2] == *id && i[3] == OUTPUT))
        .collect();
    if masks.is_empty() {
        return words;
    }
    let uint = all.iter().find(|(op, i)| *op == TYPE_INT && i[2..] == [32, 0]).expect("the mask's type").1[1];
    let mut bound = words[BOUND];
    let mut id = || {
        bound += 1;
        bound - 1
    };
    let [zero, one, array, array_pointer] = std::array::from_fn(|_| id());
    let mut word_pointer = 0;
    let mut out = words[..HEADER].to_vec();
    let mut declared = false;
    let mut emit = |op: u32, operands: &[u32]| {
        out.push((operands.len() as u32 + 1) << 16 | op);
        out.extend(operands);
    };
    for (op, i) in &all {
        match *op {
            VARIABLE if masks.contains(&i[2]) => {
                if !declared {
                    declared = true;
                    emit(CONSTANT, &[uint, zero, 0]);
                    emit(CONSTANT, &[uint, one, 1]);
                    emit(TYPE_ARRAY, &[array, uint, one]);
                    emit(TYPE_POINTER, &[array_pointer, OUTPUT, array]);
                }
                // The variable's own type is the pointer to a word its store needs.
                word_pointer = i[1];
                emit(VARIABLE, &[array_pointer, i[2], OUTPUT]);
            }
            STORE if masks.contains(&i[1]) => {
                let element = id();
                emit(ACCESS_CHAIN, &[word_pointer, element, i[1], zero]);
                emit(STORE, &[element, i[2]]);
            }
            _ => emit(*op, &i[1..]),
        }
    }
    out[BOUND] = bound;
    out
}

/// The literals `var<private>` words in the shaders start from to be made specialisation
/// constants: the high half marks them, the low half is the constant's SpecId.
const SPEC_MAGIC: u32 = 0x5BEC_0000;

/// Turns the shaders' marked private words into specialisation constants. A word is written in
/// WGSL as `var<private> spec_x: u32 = 0x5BEC00nn;`; naga will not fold such a variable, and
/// writes its initialiser as an `OpConstant` of that literal. Here that constant becomes an
/// `OpSpecConstant` with SpecId nn (default 0, and 1 for nn = 0, which is the "generic" switch),
/// and every load of the variable becomes a use of the constant itself. The literal must be used
/// by nothing but that variable's initialiser, and the variable by nothing but loads: anything
/// else is an error, as it would not be specialised. The float arithmetic of such a module is marked
/// `NoContraction`, so that the driver's folding of the constants cannot change its rounding, unless
/// `fused`.
fn specialisation_constants(words: Vec<u32>, fused: bool) -> Result<Vec<u32>, String> {
    const HEADER: usize = 5;
    const NAME: u32 = 5;
    const TYPE_INT: u32 = 21;
    const CONSTANT: u32 = 43;
    const SPEC_CONSTANT: u32 = 50;
    const VARIABLE: u32 = 59;
    const LOAD: u32 = 61;
    const DECORATE: u32 = 71;
    const COPY_OBJECT: u32 = 83;
    const SPEC_ID: u32 = 1;
    const NO_CONTRACTION: u32 = 42;
    // OpFAdd, OpFSub, OpFMul, OpVectorTimesScalar, OpMatrixTimesScalar, OpVectorTimesMatrix, OpMatrixTimesVector,
    // OpMatrixTimesMatrix, OpOuterProduct, OpDot.
    const FLOAT_ARITHMETIC: [u32; 10] = [129, 131, 133, 142, 143, 144, 145, 146, 147, 148];
    const PRIVATE: u32 = 6;

    let mut all = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        all.push((words[at] & 0xFFFF, words[at..at + len].to_vec()));
        at += len;
    }
    let Some(uint) = all.iter().find(|(op, i)| *op == TYPE_INT && i[2..] == [32, 0]).map(|(_, i)| i[1]) else {
        return Ok(words);
    };
    let marked: std::collections::BTreeMap<u32, u32> = all
        .iter()
        .filter(|(op, i)| *op == CONSTANT && i[1] == uint && i[3] >> 16 == SPEC_MAGIC >> 16)
        .map(|(_, i)| (i[2], i[3] & 0xFFFF))
        .collect();
    if marked.is_empty() {
        return Ok(words);
    }
    let mut numbers: Vec<u32> = marked.values().copied().collect();
    numbers.sort();
    numbers.dedup();
    if numbers.len() != marked.len() {
        return Err("two marked constants share a number".into());
    }
    let mut variables = std::collections::HashMap::new();
    for (op, i) in &all {
        if *op == VARIABLE && i.len() > 4 && marked.contains_key(&i[4]) {
            if i[3] != PRIVATE {
                return Err(format!("marked constant {:#x} initialises something that is not a private variable", marked[&i[4]]));
            }
            variables.insert(i[2], i[4]);
        }
    }
    for (&id, number) in &marked {
        let initialises = variables.values().filter(|&&c| c == id).count();
        let uses: usize = all
            .iter()
            .filter(|(op, i)| !(*op == CONSTANT && i[2] == id))
            .map(|(op, i)| operand_ids(*op, i).iter().filter(|&&w| w == id).count())
            .sum();
        if initialises != 1 || uses != 1 {
            return Err(format!("marked constant {number} is used {uses} times and initialises {initialises} variables, not once"));
        }
    }
    for (op, i) in &all {
        for (&var, number) in variables.iter().map(|(v, c)| (v, marked[c])) {
            let mentions = operand_ids(*op, i).contains(&var);
            let allowed = (*op == VARIABLE && i[2] == var) || (*op == LOAD && i[3] == var) || *op == NAME;
            if mentions && !allowed {
                return Err(format!("marked word {number} is used by an instruction other than a load (opcode {op})"));
            }
        }
    }

    let mut out = words[..HEADER].to_vec();
    let mut emit = |op: u32, operands: &[u32]| {
        out.push((operands.len() as u32 + 1) << 16 | op);
        out.extend(operands);
    };
    let mut decorated = false;
    for (op, i) in &all {
        // Decorations go before the first type.
        if !decorated && (19..=39).contains(op) {
            decorated = true;
            for (&id, &number) in &marked {
                emit(DECORATE, &[id, SPEC_ID, number]);
            }
            // The driver must not fuse multiplications and additions (or not) depending on what it
            // could fold: a pipeline's pictures are the same however it was made. (But where the
            // shader says it may: the path tracer, which has one pipeline, and no picture to match.)
            for (op, i) in all.iter().filter(|_| !fused) {
                if FLOAT_ARITHMETIC.contains(op) {
                    emit(DECORATE, &[i[2], NO_CONTRACTION]);
                }
            }
        }
        match *op {
            CONSTANT if marked.contains_key(&i[2]) => {
                emit(SPEC_CONSTANT, &[i[1], i[2], u32::from(marked[&i[2]] == 0)]);
            }
            LOAD if variables.contains_key(&i[3]) => emit(COPY_OBJECT, &[i[1], i[2], variables[&i[3]]]),
            _ => emit(*op, &i[1..]),
        }
    }
    Ok(out)
}

/// The words of an instruction that can be ids: all after the opcode, but for the literals of
/// the instructions that have them (a literal that equals an id must not count as a use).
fn operand_ids(op: u32, i: &[u32]) -> Vec<u32> {
    let before = |n: usize| i[1..n.min(i.len())].to_vec();
    match op {
        // OpExtInst: type, result, set, then the instruction's number, then ids.
        12 => [before(4), i[5.min(i.len())..].to_vec()].concat(),
        // OpCompositeExtract, OpCompositeInsert and OpVectorShuffle: ids, then literals.
        81 => before(4),
        82 | 79 => before(5),
        // OpSwitch: selector and default, then (literal, label) pairs.
        251 => [before(3), i[3.min(i.len())..].chunks(2).filter_map(|pair| pair.get(1).copied()).collect()].concat(),
        // OpConstant and the decorations: a literal after the ids.
        43 => before(3),
        // Names and decorations: an id, then literals; an entry point: its function, then a name.
        5 | 6 | 16 | 71 | 72 => before(2),
        15 => i[2..3.min(i.len())].to_vec(),
        // OpSource, OpSourceExtension, OpExtension, OpMemoryModel and OpCapability: literals
        // alone; OpExtInstImport, OpTypeInt and OpTypeFloat: a result, then literals; OpTypeImage:
        // a result and the sampled type, then literals.
        3 | 4 | 10 | 14 | 17 => Vec::new(),
        11 | 21 | 22 => before(2),
        25 => before(3),
        _ => i[1..].to_vec(),
    }
}

fn main() {
    let mut failed = false;
    for shader in shaders() {
        let wgsl = shader.sources.iter().map(|s| s.display().to_string()).collect::<Vec<_>>().join(" + ");
        match shader.source().and_then(|source| compile(&source, shader.entry)) {
            Ok(bytes) => {
                std::fs::write(&shader.spv, &bytes).unwrap_or_else(|e| panic!("{}: {e}", shader.spv.display()));
                println!("{wgsl} -> {} ({} bytes)", shader.spv.display(), bytes.len());
            }
            Err(e) => {
                eprintln!("{wgsl}:\n{e}");
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_shaders_are_up_to_date() {
        for shader in shaders() {
            let fresh = compile(&shader.source().unwrap(), shader.entry).unwrap();
            let saved = std::fs::read(&shader.spv).unwrap_or_default();
            assert!(fresh == saved, "{} is stale: run `cargo run -p sb4-shaders`", shader.spv.display());
        }
    }

    #[test]
    fn names_keep_and_leave_out_lines() {
        let text = "a\r\n//#if X\r\nb\r\n//#else\r\nc\r\n//#endif\r\n//#if !X\r\nd\r\n//#if Y\r\ne\r\n//#endif\r\n//#endif\r\nf";
        assert_eq!(preprocess(text, &[]).unwrap(), "a\r\n\r\n\r\n\r\nc\r\n\r\n\r\nd\r\n\r\n\r\n\r\n\r\nf");
        assert_eq!(preprocess(text, &["X", "Y"]).unwrap(), "a\r\n\r\nb\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\n\r\nf");
        assert_eq!(preprocess(text, &["Y"]).unwrap(), "a\r\n\r\n\r\n\r\nc\r\n\r\n\r\nd\r\n\r\ne\r\n\r\n\r\nf");
        assert!(preprocess("//#if X\nb", &[]).is_err());
        assert!(preprocess("//#endif", &[]).is_err());
    }
}
