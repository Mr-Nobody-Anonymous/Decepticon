use super::*;
use serde::Deserialize;
use std::sync::Arc;

use crate::engagement_backend::EngagementBackend;
use quantum_agent_harness::prelude::{BackendRef, StateBackend};
use serde_json::json;

#[derive(Deserialize)]
struct Case {
    plan: Opplan,
    saved_at: String,
    expected: String,
}

#[test]
fn python_opplan_file_layout_matches() {
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("../../../fixtures/opplan_file_cases.json"))
            .expect("recorded Python files");
    for (index, case) in cases.into_iter().enumerate() {
        assert_eq!(
            file_text(&case.plan, &case.saved_at).unwrap(),
            case.expected,
            "file case {index}"
        );
    }
}

#[test]
fn missing_file_detection_matches_python_revision_guard() {
    assert!(is_missing("file_not_found: /workspace/plan/opplan.json"));
    assert!(is_missing("File '/workspace/plan/opplan.json' not found"));
    assert!(!is_missing("permission denied"));
}

#[tokio::test]
async fn state_backend_writes_then_checks_disk_revision_before_edit() {
    let backend: BackendRef = Arc::new(EngagementBackend::new(Arc::new(StateBackend), false));
    let mut plan = Opplan {
        engagement_name: "demo".into(),
        threat_profile: "apt-x".into(),
        objectives: Vec::new(),
        revision: 1,
        facts: Vec::new(),
    };
    let input = json!({"workspace_path":"/workspace/run-a"});
    let files = save(&backend, &input, None, None, &plan, 0)
        .await
        .expect("first save")
        .expect("state backend files");
    let saved: Value = serde_json::from_str(
        files["/workspace/run-a/plan/opplan.json"]["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(saved["schema_version"], "2");
    assert_eq!(saved["revision"], 1);
    assert_eq!(saved["summary"]["total"], 0);

    let state = json!({"workspace_path":"/workspace/run-a","files":files});
    plan.revision = 2;
    let changed = save(&backend, &state, None, None, &plan, 1)
        .await
        .expect("revision two")
        .expect("changed file");
    let edited: Value = serde_json::from_str(
        changed["/workspace/run-a/plan/opplan.json"]["content"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(edited["revision"], 2);
    assert_eq!(
        save(&backend, &state, None, None, &plan, 0)
            .await
            .unwrap_err(),
        "OPPLAN changed on disk: expected revision 0, found 1"
    );
    assert_eq!(
        save(&backend, &json!({}), None, None, &plan, 0)
            .await
            .unwrap_err(),
        "No engagement workspace backend is configured"
    );
}

#[tokio::test]
async fn large_opplan_update_uses_upload_files_instead_of_edit() {
    use quantum_agent_harness::backends::{
        Backend, BackendCx, DeleteResult, DownloadResponse, EditResult, GlobResult, GrepResult,
        LsResult, ReadResult, UploadResponse, WriteResult,
    };
    use quantum_agent_harness::prelude::{Fail, FilesystemBackend};
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Mutex;

    type Fut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

    struct LargeGuardBackend {
        inner: FilesystemBackend,
        edits: Mutex<usize>,
        uploads: Mutex<usize>,
    }

    impl Backend for LargeGuardBackend {
        fn ls<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            path: &'a str,
        ) -> Fut<'a, Result<LsResult, Fail>> {
            self.inner.ls(cx, path)
        }
        fn read<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            path: &'a str,
            offset: i64,
            limit: i64,
        ) -> Fut<'a, Result<ReadResult, Fail>> {
            self.inner.read(cx, path, offset, limit)
        }
        fn write<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            path: &'a str,
            content: &'a str,
        ) -> Fut<'a, WriteResult> {
            self.inner.write(cx, path, content)
        }
        fn edit<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            path: &'a str,
            old: &'a str,
            new: &'a str,
            replace_all: bool,
        ) -> Fut<'a, EditResult> {
            *self.edits.lock().unwrap() += 1;
            if old.len() + new.len() > EDIT_INLINE_BYTE_LIMIT {
                let error = format!("Error editing file '{path}': invalid_path");
                return Box::pin(async move {
                    EditResult {
                        error: Some(error),
                        ..Default::default()
                    }
                });
            }
            self.inner.edit(cx, path, old, new, replace_all)
        }
        fn delete<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
            self.inner.delete(cx, path)
        }
        fn grep<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            pattern: &'a str,
            path: Option<&'a str>,
            glob: Option<&'a str>,
            max_count: Option<usize>,
        ) -> Fut<'a, GrepResult> {
            self.inner.grep(cx, pattern, path, glob, max_count)
        }
        fn glob<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            pattern: &'a str,
            path: Option<&'a str>,
        ) -> Fut<'a, Result<GlobResult, Fail>> {
            self.inner.glob(cx, pattern, path)
        }
        fn download_files<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            paths: &'a [String],
        ) -> Fut<'a, Vec<DownloadResponse>> {
            self.inner.download_files(cx, paths)
        }
        fn upload_files<'a>(
            &'a self,
            cx: &'a mut BackendCx,
            files: &'a [(String, Vec<u8>)],
        ) -> Option<Fut<'a, Vec<UploadResponse>>> {
            *self.uploads.lock().unwrap() += 1;
            self.inner.upload_files(cx, files)
        }
        fn uses_state(&self) -> bool {
            false
        }
    }

    let root = tempfile::tempdir().unwrap();
    let raw = Arc::new(LargeGuardBackend {
        inner: FilesystemBackend::new(root.path(), true),
        edits: Mutex::new(0),
        uploads: Mutex::new(0),
    });
    let backend: BackendRef = Arc::new(EngagementBackend::new(raw.clone(), false));
    let mut plan: Opplan = serde_json::from_value(json!({
        "engagement_name": "demo",
        "threat_profile": "apt-x",
        "revision": 1,
        "facts": [],
        "objectives": [{
            "id": "OBJ-001",
            "phase": "recon",
            "title": "Large plan",
            "description": "x".repeat(28_000),
            "acceptance_criteria": ["done"],
            "priority": 1,
            "status": "pending",
            "mitre": [],
            "opsec": "standard",
            "opsec_notes": "",
            "c2_tier": "interactive",
            "concessions": [],
            "blocked_by": [],
            "any_of": [],
            "owner": "",
            "notes": "",
            "parent_id": null
        }]
    }))
    .unwrap();
    let input = json!({"workspace_path": "/workspace/run-a"});
    save(&backend, &input, None, None, &plan, 0)
        .await
        .expect("initial write");
    plan.revision = 2;
    plan.objectives[0].notes = "updated".into();
    save(&backend, &input, None, None, &plan, 1)
        .await
        .expect("large upload save");
    assert_eq!(*raw.uploads.lock().unwrap(), 1);
    assert_eq!(*raw.edits.lock().unwrap(), 0);
}
