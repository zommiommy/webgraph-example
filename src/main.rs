use std::path::Path;
use anyhow::{Context, Result};
use dsi_bitstream::traits::BigEndian;
use tempfile::Builder;
use webgraph::prelude::*;
use std::time::SystemTime;
use std::io::Write;

/// Creates all parent directories of the given file path.
pub fn create_parent_dir(file_path: impl AsRef<Path>) -> Result<()> {
    // ensure that the dst directory exists
    if let Some(parent_dir) = file_path.as_ref().parent() {
        std::fs::create_dir_all(parent_dir).with_context(|| {
            format!(
                "Failed to create the directory {:?}",
                parent_dir.to_string_lossy()
            )
        })?;
    }
    Ok(())
}

/// Initialize the env logger with a custom format that includes the timestamp, elapsed time, log level, thread ID, target, and message.
pub fn init_env_logger() -> Result<()> {
    use jiff::SpanRound;
    use jiff::fmt::friendly::{Designator, Spacing, SpanPrinter};

    let mut builder =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"));

    let start = std::time::Instant::now();
    let printer = SpanPrinter::new()
        .spacing(Spacing::None)
        .designator(Designator::Compact);
    let span_round = SpanRound::new()
        .largest(jiff::Unit::Day)
        .smallest(jiff::Unit::Millisecond)
        .days_are_24_hours();

    builder.format(move |buf, record| {
        let Ok(ts) = jiff::Timestamp::try_from(SystemTime::now()) else {
            return Err(std::io::Error::other("Failed to get timestamp"));
        };
        let style = buf.default_level_style(record.level());
        let elapsed = start.elapsed();
        let span = jiff::Span::new()
            .seconds(elapsed.as_secs() as i64)
            .milliseconds(elapsed.subsec_millis() as i64);
        let span = span.round(span_round).expect("Failed to round span");
        writeln!(
            buf,
            "{} {} {style}{}{style:#} [{:?}] {} - {}",
            ts.strftime("%F %T%.3f"),
            printer.span_to_string(&span),
            record.level(),
            std::thread::current().id(),
            record.target(),
            record.args()
        )
    });
    builder.init();
    Ok(())
}

/// Builds a BVGraph from an iterator of (source, target) pairs, the number of nodes, and the destination path for the output graph.
pub fn build_bvgraph(pairs: impl Iterator<Item = (usize, usize)>, num_nodes: usize, dst: impl AsRef<Path>, tmp_dir: impl AsRef<Path>) -> Result<()> {
    // Sort and partition arcs for parallel compression
    let conf = ParSortedGraph::config()
        .dedup()
        // set the maximum memory usable for sorting and partitioning to 50% of the total memory
        .memory_usage(MemoryUsage::from_perc(50.0));
    let sorted = conf.sort_pairs(num_nodes, pairs)?;

    create_parent_dir(&dst)?;
    create_parent_dir(&tmp_dir)?;

    let mut builder = BvCompConf::new(&dst)
        // to customzie codes and compression settings
        .comp_flags(CompFlags { ..Default::default() })
        .tmp_dir(tmp_dir.as_ref().join("comp-nat"));

    let thread_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .build()
        .expect("Failed to create thread pool");

    thread_pool.install(|| builder.par_comp::<BigEndian, _>(sorted))?;




    Ok(())
}

/// Build the Elias-Fano index (.ef) for a BVGraph at the given basename.
fn build_ef_for(basename: &Path) -> Result<()> {
    use dsi_progress_logger::prelude::*;
    use epserde::prelude::*;
    use std::fs::File;
    use std::io::{BufReader, BufWriter, Seek};
    use sux::prelude::*;
    use sux::traits::TryIntoUnaligned;

    let properties_path = basename.with_extension(PROPERTIES_EXTENSION);
    let f = File::open(&properties_path)
        .with_context(|| format!("Could not open {}", properties_path.display()))?;
    let map = java_properties::read(BufReader::new(f))
        .with_context(|| format!("Could not read properties from {}", properties_path.display()))?;
    let num_nodes: usize = map
        .get("nodes")
        .context("Missing 'nodes' in properties")?
        .parse()?;

    let graph_path = basename.with_extension(GRAPH_EXTENSION);
    let file_len = 8 * File::open(&graph_path)
        .with_context(|| format!("Could not open {}", graph_path.display()))?
        .seek(std::io::SeekFrom::End(0))?;

    let offsets_path = basename.with_extension(OFFSETS_EXTENSION);
    let mut pl = progress_logger!(display_memory = true, item_name = "node");
    pl.expected_updates(num_nodes);

    let ef = if offsets_path.exists() {
        log::info!("Building Elias-Fano from offsets at '{}'", offsets_path.display());
        pl.start("Building Elias-Fano from offsets...");
        let ef = build_ef(num_nodes, file_len, &offsets_path, &mut pl)?;
        pl.done();
        ef
    } else {
        log::info!("No offsets file, reading graph to build Elias-Fano");
        let seq_graph = BvGraphSeq::with_basename(basename)
            .endianness::<BigEndian>()
            .load()
            .with_context(|| format!("Could not load graph at {}", basename.display()))?;
        pl.start("Building Elias-Fano from graph...");
        let mut efb = EliasFanoBuilder::new(num_nodes + 1, file_len);
        let mut iter = seq_graph.offset_deg_iter();
        for (offset, _degree) in iter.by_ref() {
            efb.push(offset as _);
            pl.light_update();
        }
        efb.push(iter.get_pos() as _);
        pl.done();
        let ef = efb.build();
        unsafe {
            ef.map_high_bits(
                SelectAdaptConst::<_, _, LOG2_ONES_PER_INVENTORY, LOG2_WORDS_PER_SUBINVENTORY>::new,
            )
            .try_into_unaligned()?
        }
    };

    let ef_path = basename.with_extension(EF_EXTENSION);
    let mut ef_file = BufWriter::new(
        File::create(&ef_path)
            .with_context(|| format!("Could not create {}", ef_path.display()))?,
    );
    unsafe {
        ef.serialize(&mut ef_file)
            .with_context(|| format!("Could not serialize Elias-Fano to {}", ef_path.display()))
    }?;

    Ok(())
}

/// Build the degree cumulative function (.dcf) for a BVGraph at the given basename.
fn build_dcf_for(basename: &Path) -> Result<()> {
    use dsi_progress_logger::prelude::*;
    use epserde::prelude::*;
    use std::fs::File;
    use std::io::{BufReader, BufWriter};
    use sux::prelude::*;
    use sux::traits::TryIntoUnaligned;

    let properties_path = basename.with_extension(PROPERTIES_EXTENSION);
    let f = File::open(&properties_path)
        .with_context(|| format!("Could not open {}", properties_path.display()))?;
    let map = java_properties::read(BufReader::new(f))?;
    let num_nodes: usize = map
        .get("nodes")
        .context("Missing 'nodes' in properties")?
        .parse()?;
    let num_arcs: u64 = map
        .get("arcs")
        .context("Missing 'arcs' in properties")?
        .parse()?;

    let seq_graph = BvGraphSeq::with_basename(basename)
        .endianness::<BigEndian>()
        .load()
        .with_context(|| format!("Could not load graph at {}", basename.display()))?;

    let mut pl = progress_logger!(
        display_memory = true,
        item_name = "node",
        expected_updates = Some(num_nodes),
    );
    pl.start("Building degree cumulative function...");

    let mut efb = EliasFanoBuilder::new(num_nodes + 1, num_arcs);
    efb.push(0);
    let mut cumul_deg = 0u64;
    for (_offset, degree) in seq_graph.offset_deg_iter() {
        cumul_deg += degree as u64;
        efb.push(cumul_deg);
        pl.light_update();
    }
    pl.done();

    let ef = efb.build();
    let dcf: DCF = unsafe {
        ef.map_high_bits(|bits| {
            SelectZeroAdaptConst::<_, _, LOG2_ONES_PER_INVENTORY, LOG2_WORDS_PER_SUBINVENTORY>::new(
                SelectAdaptConst::<_, _, LOG2_ONES_PER_INVENTORY, LOG2_WORDS_PER_SUBINVENTORY>::new(
                    bits,
                ),
            )
        })
        .try_into_unaligned()?
    };

    let dcf_path = basename.with_extension(DEG_CUMUL_EXTENSION);
    let mut dcf_file = BufWriter::new(
        File::create(&dcf_path)
            .with_context(|| format!("Could not create {}", dcf_path.display()))?,
    );
    unsafe {
        dcf.serialize(&mut dcf_file)
            .with_context(|| format!("Could not serialize DCF to {}", dcf_path.display()))
    }?;

    Ok(())
}

/// Compress a graph using Layered Label Propagation (LLP).
///
/// Takes the basename of an existing BVGraph (e.g. "graph") produced by
/// `build_bvgraph`, and produces an LLP-compressed version at `dst`.
///
/// Pipeline:
/// 1. Build EF for source graph
/// 2. Compute BFS permutation
/// 3. Apply BFS permutation
/// 4. Symmetrize (remove self-loops)
/// 5. Build EF + DCF for symmetrized graph
/// 6. Run LLP
/// 7. Compose BFS + LLP permutations
/// 8. Apply composed permutation to original graph
pub fn llp_compress(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    tmp_dir: impl AsRef<Path>,
) -> Result<()> {
    use dsi_progress_logger::prelude::*;

    let src = src.as_ref();
    let dst = dst.as_ref();
    let tmp = tmp_dir.as_ref();

    let thread_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .build()
        .context("Failed to create thread pool")?;

    // Step 1: Build EF for source graph (needed for random access)
    log::info!("LLP step 1/8: Building EF for source graph");
    build_ef_for(src)?;

    // Step 2: Compute BFS permutation
    log::info!("LLP step 2/8: Computing BFS permutation");
    let bfs_perm: Box<[usize]> = {
        let graph = BvGraph::with_basename(src)
            .mode::<LoadMmap>()
            .flags(MemoryFlags::TRANSPARENT_HUGE_PAGES | MemoryFlags::RANDOM_ACCESS)
            .endianness::<BigEndian>()
            .load()
            .context("Could not load source graph for BFS")?;
        let mut perm = vec![0usize; graph.num_nodes()];
        let mut visit = webgraph::visits::breadth_first::Seq::new(&graph);
        for (i, event) in visit.into_iter().enumerate() {
            perm[event.node] = i;
        }
        perm.into_boxed_slice()
    };

    // Step 3: Apply BFS permutation
    log::info!("LLP step 3/8: Applying BFS permutation");
    let bfs_basename = tmp.join("bfs");
    {
        let graph = BvGraph::with_basename(src)
            .endianness::<BigEndian>()
            .load()
            .context("Could not load source graph for permutation")?;
        let comp_dir = tmp.join("comp-bfs");
        std::fs::create_dir_all(&comp_dir)?;
        thread_pool.install(|| {
            let mut pl = progress_logger!(display_memory = true);
            let sorted = webgraph::transform::permute_par(
                &graph,
                &bfs_perm,
                MemoryUsage::default(),
                &mut pl,
            )?;
            let mut builder = BvCompConf::new(&bfs_basename)
                .comp_flags(CompFlags::default())
                .tmp_dir(&comp_dir);
            builder.par_comp::<BigEndian, _>(sorted)
        })?;
    }

    // Step 4: Symmetrize BFS-permuted graph (remove self-loops)
    log::info!("LLP step 4/8: Symmetrizing graph");
    build_ef_for(&bfs_basename)?;
    let symm_basename = tmp.join("symm");
    {
        let graph = BvGraph::with_basename(&bfs_basename)
            .endianness::<BigEndian>()
            .load()
            .context("Could not load BFS-permuted graph for symmetrization")?;
        let comp_dir = tmp.join("comp-symm");
        std::fs::create_dir_all(&comp_dir)?;
        thread_pool.install(|| {
            let mut pl = progress_logger!(display_memory = true);
            let sorted = webgraph::transform::symmetrize_sorted_par::<true, _>(
                &graph,
                MemoryUsage::default(),
                &mut pl,
            )?;
            let mut builder = BvCompConf::new(&symm_basename)
                .comp_flags(CompFlags::default())
                .tmp_dir(&comp_dir);
            builder.par_comp::<BigEndian, _>(sorted)
        })?;
    }

    // Step 5: Build EF + DCF for symmetrized graph
    log::info!("LLP step 5/8: Building EF + DCF for symmetrized graph");
    build_ef_for(&symm_basename)?;
    build_dcf_for(&symm_basename)?;

    // Step 6: Run LLP
    log::info!("LLP step 6/8: Running LLP");
    let llp_perm: Box<[usize]> = {
        use epserde::prelude::*;
        use predicates::prelude::*;
        use webgraph_algo::llp::preds::{MaxUpdates, MinAvgImprov, MinGain};

        let graph = BvGraph::with_basename(&symm_basename)
            .mode::<LoadMmap>()
            .flags(MemoryFlags::TRANSPARENT_HUGE_PAGES | MemoryFlags::RANDOM_ACCESS)
            .endianness::<BigEndian>()
            .load()
            .context("Could not load symmetrized graph for LLP")?;

        let deg_cumul = unsafe {
            DCF::load_mmap(
                symm_basename.with_extension(DEG_CUMUL_EXTENSION),
                Flags::TRANSPARENT_HUGE_PAGES | Flags::RANDOM_ACCESS,
            )
        }
        .context("Could not load DCF for LLP")?;

        // gamma = 2^(-i) for i = 0..=10
        let gammas: Vec<f64> = (0..=10).map(|i| 0.5_f64.powi(i)).collect();

        let predicate = MinGain::try_from(0.001)?
            .boxed()
            .or(MinAvgImprov::try_from(0.1)?)
            .boxed()
            .or(MaxUpdates::from(100))
            .boxed();

        let func_perm_gen = |n: usize, s0: u64, s1: u64| {
            let fp = funcperm::murmur(n as u64, s0, s1);
            move |x: u64| fp.get(x)
        };

        let work_dir = tmp.join("llp-work");
        std::fs::create_dir_all(&work_dir)?;

        let labels = thread_pool.install(|| {
            webgraph_algo::llp::layered_label_propagation(
                graph,
                deg_cumul.uncase(),
                gammas,
                Granularity::default(),
                0,
                predicate,
                func_perm_gen,
                &work_dir,
            )
        })?;

        webgraph_algo::labels_to_ranks(&labels)
    };

    // Step 7: Compose BFS + LLP permutations
    log::info!("LLP step 7/8: Composing permutations");
    let composed: Box<[usize]> = (0..bfs_perm.len())
        .map(|i| llp_perm[bfs_perm[i]])
        .collect::<Vec<_>>()
        .into_boxed_slice();

    // Step 8: Apply composed permutation to original graph
    log::info!("LLP step 8/8: Applying final permutation");
    create_parent_dir(dst)?;
    {
        let graph = BvGraph::with_basename(src)
            .endianness::<BigEndian>()
            .load()
            .context("Could not load source graph for final compression")?;
        let comp_dir = tmp.join("comp-final");
        std::fs::create_dir_all(&comp_dir)?;
        thread_pool.install(|| {
            let mut pl = progress_logger!(display_memory = true);
            let sorted = webgraph::transform::permute_par(
                &graph,
                &composed,
                MemoryUsage::default(),
                &mut pl,
            )?;
            let mut builder = BvCompConf::new(dst)
                .comp_flags(CompFlags::default())
                .tmp_dir(&comp_dir);
            builder.par_comp::<BigEndian, _>(sorted)
        })?;
    }

    // Build EF for the final output
    build_ef_for(dst)?;

    log::info!("LLP compression complete: {}", dst.display());
    Ok(())
}

pub fn main() -> Result<()> {
    init_env_logger()?;
    let tmp = Builder::new().prefix("bvgraph_example_").tempdir()?;
    let tmp_path = tmp.path();
    let pairs_iter = [(0, 0), (0, 1), (1, 0), (1, 2)].into_iter();
    build_bvgraph(pairs_iter, 3, tmp_path.join("graph"), &tmp)?;
    llp_compress(tmp_path.join("graph"), tmp_path.join("graph-final"), &tmp)?;
    Ok(())
}