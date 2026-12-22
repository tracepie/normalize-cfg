use normalize_cfg::{BlockKind, Cfg, EdgeKind, FunctionId, builder};

fn graph(body: &str, nested: bool) -> Result<Cfg, builder::BuildError> {
    let source = format!("fn demo() {{ {body} }}");
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_rust::LANGUAGE.into())
        .unwrap();
    let tree = parser.parse(&source, None).unwrap();
    assert!(!tree.root_node().has_error());
    let function = FunctionId {
        file: "demo.rs".into(),
        qualified_name: "demo".into(),
        start_line: 1,
    };
    let build = if nested {
        builder::build_nested
    } else {
        builder::build
    };
    build(
        &tree,
        include_str!("../../normalize-languages/src/queries/rust.cfg.scm"),
        source.as_bytes(),
        function,
        0..source.len(),
    )
}

#[test]
fn guarded_returns_do_not_rejoin_the_tail() {
    let body = "if a { return; } if b { return; } work();";
    let legacy = graph(body, false).unwrap();
    assert!(!legacy.edges.iter().any(|e| e.kind == EdgeKind::Return));
    let g = graph(body, true).unwrap();
    let returns: Vec<_> = g
        .edges
        .iter()
        .filter(|e| e.kind == EdgeKind::Return)
        .collect();
    assert_eq!(returns.len(), 2);
    for ret in returns {
        assert_eq!(ret.to, g.exit);
        assert!(
            g.edges
                .iter()
                .any(|e| e.kind == EdgeKind::ConditionalTrue && e.to == ret.from)
        );
        assert_eq!(g.edges.iter().filter(|e| e.from == ret.from).count(), 1);
    }
}

#[test]
fn nested_return_arms_never_fall_through_to_a_join() {
    let g = graph(
        "if a { if b { return; } else { return; } } else { return; }",
        true,
    )
    .unwrap();
    assert_eq!(
        g.edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Return)
            .count(),
        3
    );
    assert!(!g.edges.iter().any(|e| e.kind == EdgeKind::Fallthrough));
}

#[test]
fn nested_loop_transfers_bind_to_the_inner_loop() {
    let g = graph(
        "while x { loop { if y { break; } else { continue; } } }",
        true,
    )
    .unwrap();
    let heads: Vec<_> = g
        .blocks
        .iter()
        .filter(|b| b.kind == BlockKind::LoopHead)
        .collect();
    let exits: Vec<_> = g
        .blocks
        .iter()
        .filter(|b| b.kind == BlockKind::LoopExit)
        .collect();
    assert_eq!(heads.len(), 2);
    assert_eq!(exits.len(), 2);
    for (kind, dest) in [
        (EdgeKind::Break, exits[1].id),
        (EdgeKind::Continue, heads[1].id),
    ] {
        let edge = g.edges.iter().find(|e| e.kind == kind).unwrap();
        assert_eq!(edge.to, dest);
        assert_eq!(g.edges.iter().filter(|e| e.from == edge.from).count(), 1);
    }
}

#[test]
fn excessive_depth_is_a_gap_not_a_flattened_graph() {
    let body = format!("{} return; {}", "if a {".repeat(40), "}".repeat(40));
    assert!(matches!(
        graph(&body, true),
        Err(builder::BuildError::NestingLimit)
    ));
}
