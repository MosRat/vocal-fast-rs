//! Opt-in integration against the installed mixer. Requires Banana with an A1
//! output. Every touched parameter is restored before the test finishes.
use vocal_routing::{RouteSelection, RoutingManager, RoutingRequest, SelectionChange};

#[test]
#[ignore = "changes live Banana routing temporarily; requires a configured A1 output"]
fn live_banana_apply_and_restore() -> Result<(), Box<dyn std::error::Error>> {
    let storage = tempfile::tempdir()?;
    let manager = RoutingManager::new(storage.path().into())?;
    let status = manager.status()?;
    assert_eq!(status.edition, Some(2));
    assert!(
        status.a1_device.is_some(),
        "select an A1 output in Banana first"
    );
    let request = RoutingRequest {
        monitor: !status.monitor,
        a1_device_id: None,
    };
    let original = manager.preview(request.clone())?;
    let selection = SelectionChange {
        before: RouteSelection::default(),
        after: RouteSelection::default(),
    };
    manager.apply(request.clone(), &original.token, selection)?;
    // Run restoration even when an intermediate assertion/read fails.
    let applied = manager.status();
    let restored = manager.restore();
    restored?;
    assert!(applied?.route_ready);
    let after = manager.preview(request)?;
    assert_eq!(original.changes, after.changes);
    assert!(manager.status()?.backup_path.is_none());
    Ok(())
}
