package agentfail.hadoop;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.RawLocalFileSystem;
import org.apache.hadoop.fs.permission.FsPermission;

/**
 * Local filesystem for running Spark on Windows without winutils.exe.
 *
 * <p>Hadoop's {@link RawLocalFileSystem} emulates POSIX permissions on Windows by
 * shelling out to winutils.exe (chmod on every file it creates, "ls" when a
 * permission is read) and checks directory access through hadoop.dll. Without
 * those binaries every Parquet write fails. Permissions carry no meaning for a
 * single-user local run, so this subclass skips them: setPermission/setOwner
 * become no-ops, file statuses carry fixed defaults, and directory listing uses
 * plain java.io.
 *
 * <p>Enabled by agentfail.spark when running on Windows via
 * {@code spark.hadoop.fs.file.impl=agentfail.hadoop.WinLocalFileSystem}.
 */
public class WinLocalFileSystem extends LocalFileSystem {

    public WinLocalFileSystem() {
        super(new Raw());
    }

    /** The raw (checksum-free) layer that does the actual file I/O. */
    public static class Raw extends RawLocalFileSystem {

        @Override
        public void setPermission(Path p, FsPermission permission) {
            // Intentionally empty: no POSIX permissions on Windows.
        }

        @Override
        public void setOwner(Path p, String username, String groupname) {
            // Intentionally empty.
        }

        @Override
        public FileStatus getFileStatus(Path f) throws IOException {
            return plain(super.getFileStatus(f));
        }

        /**
         * Same contract as RawLocalFileSystem.listStatus, but lists with java.io.File:
         * Hadoop's version calls FileUtil.list, which on Windows checks read access through
         * the native NativeIO$Windows.access0 and fails with UnsatisfiedLinkError without hadoop.dll.
         */
        @Override
        public FileStatus[] listStatus(Path f) throws IOException {
            File localf = pathToFile(f);
            if (!localf.exists()) {
                throw new FileNotFoundException("File " + f + " does not exist");
            }
            if (!localf.isDirectory()) {
                return new FileStatus[] {getFileStatus(f)};
            }
            String[] names = localf.list();
            if (names == null) {
                throw new IOException("Could not list directory " + localf);
            }
            List<FileStatus> results = new ArrayList<>(names.length);
            for (String name : names) {
                try {
                    // 3-arg Path constructor keeps names containing ':' intact (as Hadoop does).
                    results.add(getFileStatus(new Path(f, new Path(null, null, name))));
                } catch (FileNotFoundException e) {
                    // Deleted between list() and stat: skip, like Hadoop.
                }
            }
            return results.toArray(new FileStatus[0]);
        }

        /** Copies a status without touching its lazily loaded permission fields. */
        private static FileStatus plain(FileStatus s) {
            if (s == null) {
                return null;
            }
            FsPermission perm = s.isDirectory() ? FsPermission.getDirDefault() : FsPermission.getFileDefault();
            return new FileStatus(s.getLen(), s.isDirectory(), s.getReplication(), s.getBlockSize(),
                    s.getModificationTime(), s.getAccessTime(), perm, "user", "user", s.getPath());
        }
    }
}
