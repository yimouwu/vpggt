"""Guard the publishable tree, including files added before ignore rules."""

from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = (
    "paper/main.tex", "paper/rebuttal/reviewer.md", "AGENTS.md",
    "REMOTE_SSH_RULES.md", "OUTPUTS_AND_PAPER_GUIDE.md",
    "logs/job.txt", "outputs/metrics.jsonl", "wandb/run/files/example.glb",
    "datasets/raw/frame.png", "checkpoints/weights.pt", "rebuttal_work/setup.py",
    "external/model.py", ".local/tmp/test", "previous_sketch_and_assets/draft",
    "reports/draft.md", "O(T)I_Loop/notes.md", "example/secret.safetensors",
    "latest.pth", "scratch.ckpt", "model.onnx", "optimizer.bin",
    "key.pem", ".env.local", ".continue/config.yaml", "private.code-workspace",
)
PUBLIC = (
    "vpggt/datasets/sensor.py", "configs/smoke_C2.py", "example/demo/images/1.jpg",
    "eval/eval_prior_pose.py", "tests/test_public_tree.py", "PROGRESS.md",
)


class PublicTreeTest(unittest.TestCase):
    def test_clean_checkout_exclusions(self):
        # Use a fresh repository so local info/exclude or a global gitignore
        # cannot mask a missing rule in the committed .gitignore.
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q", td], check=True)
            (Path(td) / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
            result = subprocess.run(
                ["git", "-c", "core.excludesFile=/dev/null", "check-ignore",
                 "--no-index", "-z", "--stdin"], cwd=td, text=True, check=True,
                input="\0".join(PRIVATE + PUBLIC) + "\0", capture_output=True,
            )
            self.assertEqual(set(result.stdout.rstrip("\0").split("\0")), set(PRIVATE))

    def test_index_does_not_override_exclusions(self):
        paths = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--ignored", "--exclude-from=.gitignore"],
            cwd=ROOT, text=True,
        )
        self.assertEqual(paths.split("\0")[:-1], [])


if __name__ == "__main__":
    unittest.main()
