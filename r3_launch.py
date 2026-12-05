"""Thin launcher: spawned DataLoader workers (Windows) import only this file, not the heavy top-level imports of run_revision.

Usage: python r3_launch.py <run_revision arguments>
"""
if __name__ == '__main__':
    import run_revision
    run_revision.main()
