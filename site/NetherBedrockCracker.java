import java.io.IOException;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;
import java.util.concurrent.ConcurrentSkipListSet;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Nether Bedrock Cracker - Minecraft JAVA EDITION 1.18+ only.
 *
 * Finds the lower 48 bits of a world seed ("structure seed") from Nether bedrock
 * positions on the floor (y 1..4) and roof (y 123..126). The best layers are y=4
 * and y=123 because bedrock there is only 20% likely, so each bedrock block carries
 * about 2.3 bits of information.
 *
 * HOW THE GAME DECIDES BEDROCK (Nether uses legacy_random_source = true):
 *
 *   worldRng  = LegacyRandomSource(worldSeed)            // only the low 48 bits matter
 *   F0        = worldRng.nextLong()                       // forkPositional()
 *   R1        = LegacyRandomSource((long) name.hashCode() ^ F0)   // fromHashOf(name)
 *   F1        = R1.nextLong()                             // forkPositional()
 *   cell RNG  = LegacyRandomSource(Mth.getSeed(x,y,z) ^ F1)       // at(x,y,z)
 *   k         = cellRng.next(24)                          // nextFloat() == k / 2^24
 *
 *   name = "minecraft:bedrock_floor" or "minecraft:bedrock_roof"
 *   floor: bedrock if  nextFloat < lerp(y/5, 1, 0)           (y = 0 always, y >= 5 never)
 *   roof : bedrock if NOT (nextFloat < map(y, 122, 127, 1, 0)) (y = 127 always, y <= 122 never)
 *
 * HOW THE SEARCH WORKS
 *   Cell state0 = g ^ K where g = Mth.getSeed(x,y,z) (low 48 bits) and K is a 48-bit
 *   key per surface. Split K = KH*2^24 + KL. Then the 24-bit output is
 *       k = ( X(gL ^ KL) + 0xECE66D * (gH ^ KH) ) mod 2^24
 *   where X depends only on KL. For each of the 2^24 values of KL we walk ONLY the KH
 *   values that make the most selective cell land in its allowed interval (the multiply is
 *   invertible mod 2^24, so those KH form an arithmetic progression), and test the rest.
 *   Surviving keys are inverted back to the world seed through the two nextLong() calls
 *   (2^16 tries each) and every candidate is re-verified against all cells with the forward model.
 *
 * USAGE (Java 11+):
 *   java NetherBedrockCracker.java crack cells.txt [--threads N] [--kl-from A --kl-to B]
 *   java NetherBedrockCracker.java predict <worldSeed> <x0> <z0>    (prints 16x16 maps, to validate)
 *   java NetherBedrockCracker.java check <worldSeed> cells.txt      (does this seed match your cells?)
 *   java NetherBedrockCracker.java selftest
 *
 * cells.txt: one cell per line:  x y z [B|N]    B = bedrock (default), N = natural solid non-bedrock
 */
public class NetherBedrockCracker {

    // ---------------------------------------------------------------- constants
    static final long A = 0x5DEECE66DL;
    static final long C = 0xBL;
    static final long MASK48 = (1L << 48) - 1;
    static final int MASK24 = (1 << 24) - 1;
    static final long A_INV = BigInteger.valueOf(A).modInverse(BigInteger.ONE.shiftLeft(48)).longValue();
    static final int AL = (int) (A & MASK24);   // 0xECE66D
    static final int AH = (int) (A >>> 24);     // 0x5DE
    static final int AL_INV = BigInteger.valueOf(AL).modInverse(BigInteger.ONE.shiftLeft(24)).intValue();

    static final String FLOOR_NAME = "minecraft:bedrock_floor";
    static final String ROOF_NAME = "minecraft:bedrock_roof";
    static final long FLOOR_HASH48 = ((long) FLOOR_NAME.hashCode()) & MASK48;
    static final long ROOF_HASH48 = ((long) ROOF_NAME.hashCode()) & MASK48;

    // ---------------------------------------------------------------- game model
    /** net.minecraft.util.Mth.getSeed(int,int,int) */
    static long mthGetSeed(int x, int y, int z) {
        long l = (long) (x * 3129871) ^ (long) z * 116129781L ^ (long) y;
        l = l * l * 42317861L + l * 11L;
        return l >> 16;
    }

    /** new LegacyRandomSource(ctorSeed).nextLong() */
    static long legacyNextLong(long ctorSeed) {
        long s = (ctorSeed ^ A) & MASK48;
        s = (s * A + C) & MASK48;
        int hi = (int) (s >> 16);
        s = (s * A + C) & MASK48;
        int lo = (int) (s >> 16);
        return ((long) hi << 32) + lo;
    }

    static long factoryF0(long worldSeed) {
        return legacyNextLong(worldSeed);
    }

    static long factoryF1(long f0, String name) {
        return legacyNextLong((long) name.hashCode() ^ f0);
    }

    /** new LegacyRandomSource(getSeed(x,y,z) ^ F1).next(24)  ==  nextFloat() * 2^24 */
    static int cellK(long f1, int x, int y, int z) {
        long m = mthGetSeed(x, y, z) ^ f1;
        long s = (m ^ A) & MASK48;
        s = (s * A + C) & MASK48;
        return (int) (s >> 24);
    }

    static double lerp(double t, double a, double b) { return a + t * (b - a); }
    static double inverseLerp(double v, double a, double b) { return (v - a) / (b - a); }

    /** Vanilla's VerticalGradient probability d(y): gradient is true when nextFloat < d. */
    static double gradient(boolean roof, int y) {
        return roof ? lerp(inverseLerp(y, 122, 127), 1.0, 0.0) : lerp(inverseLerp(y, 0, 5), 1.0, 0.0);
    }

    /** Independent re-implementation of the surface rule, used for verification and prediction. */
    static boolean isBedrock(boolean roof, int y, int k) {
        double f = (double) ((float) k * 5.9604645E-8F);
        if (!roof) {
            if (y <= 0) return true;
            if (y >= 5) return false;
            return f < gradient(false, y);
        } else {
            if (y >= 127) return true;
            if (y <= 122) return false;
            return !(f < gradient(true, y));
        }
    }

    // ---------------------------------------------------------------- cells
    static final class Cell {
        final int x, y, z;
        final boolean roof, bedrock;
        final int lo, hi;      // allowed k range [lo, hi)
        final int w;           // hi - lo
        final int gL, gH;      // halves of the low 48 bits of Mth.getSeed

        Cell(int x, int y, int z, boolean bedrock) {
            this.x = x; this.y = y; this.z = z; this.bedrock = bedrock;
            if (y >= 1 && y <= 4) roof = false;
            else if (y >= 123 && y <= 126) roof = true;
            else throw new IllegalArgumentException("y=" + y + " carries no information (use y 1..4 or 123..126)");
            int cnt = (int) Math.ceil(gradient(roof, y) * 16777216.0); // k in [0,cnt) <=> gradient true
            boolean gradTrue = roof ? !bedrock : bedrock;
            lo = gradTrue ? 0 : cnt;
            hi = gradTrue ? cnt : (1 << 24);
            w = hi - lo;
            long g = mthGetSeed(x, y, z) & MASK48;
            gL = (int) (g & MASK24);
            gH = (int) (g >>> 24);
        }

        double bits() { return -Math.log((double) w / 16777216.0) / Math.log(2); }
        public String toString() { return x + " " + y + " " + z + (bedrock ? " B" : " N"); }
    }

    static List<Cell> readCells(String file) throws IOException {
        List<Cell> cells = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        int lineNo = 0;
        for (String line : Files.readAllLines(Paths.get(file))) {
            lineNo++;
            int hash = line.indexOf('#');
            if (hash >= 0) line = line.substring(0, hash);
            line = line.trim();
            if (line.isEmpty()) continue;
            String[] p = line.split("[\\s,]+");
            if (p.length < 3) throw new IllegalArgumentException("line " + lineNo + ": need x y z [B|N]");
            int x = Integer.parseInt(p[0]), y = Integer.parseInt(p[1]), z = Integer.parseInt(p[2]);
            boolean b = p.length < 4 || p[3].equalsIgnoreCase("B");
            if (p.length >= 4 && !b && !p[3].equalsIgnoreCase("N"))
                throw new IllegalArgumentException("line " + lineNo + ": 4th column must be B or N");
            if (!seen.add(x + "," + y + "," + z)) { System.err.println("warning: duplicate cell ignored (line " + lineNo + ")"); continue; }
            cells.add(new Cell(x, y, z, b));
        }
        return cells;
    }

    // ---------------------------------------------------------------- forward check
    static boolean matches(long worldSeed, List<Cell> cells) {
        long f0 = factoryF0(worldSeed);
        long f1Floor = factoryF1(f0, FLOOR_NAME), f1Roof = factoryF1(f0, ROOF_NAME);
        for (Cell c : cells) {
            int k = cellK(c.roof ? f1Roof : f1Floor, c.x, c.y, c.z);
            if (isBedrock(c.roof, c.y, k) != c.bedrock) return false;
        }
        return true;
    }

    // ---------------------------------------------------------------- inversion
    /**
     * Given the LOW 48 BITS of a LegacyRandomSource.nextLong() result, return every constructor seed
     * (low 48 bits) that can produce it. Expect about one.
     */
    static long[] invertNextLongLow48(long low48) {
        int lo = (int) low48;
        int hi16 = (int) ((((low48 >>> 32) & 0xFFFF) + (lo < 0 ? 1 : 0)) & 0xFFFF);
        long top = ((long) lo & 0xFFFFFFFFL) << 16;           // state after 2nd next(32), minus 16 unknown low bits
        long a1 = ((top - C) * A_INV) & MASK48;               // matching state after 1st next(32), t = 0
        long[] out = new long[4];
        int n = 0;
        for (int t = 0; t < 65536; t++, a1 = (a1 + A_INV) & MASK48) {
            if (((a1 >>> 16) & 0xFFFF) != hi16) continue;
            long a0 = ((a1 - C) * A_INV) & MASK48;
            if (n == out.length) out = Arrays.copyOf(out, n * 2);
            out[n++] = (a0 ^ A) & MASK48;
        }
        return Arrays.copyOf(out, n);
    }

    /** Surface key K (48 bits) -> every world seed low-48 that produces it. */
    static void resolveKey(long key48, boolean roof, List<Cell> all, Set<Long> found) {
        long f1low = (key48 ^ A) & MASK48;
        long hash48 = roof ? ROOF_HASH48 : FLOOR_HASH48;
        for (long r48 : invertNextLongLow48(f1low)) {
            long f0low = (r48 ^ hash48) & MASK48;
            for (long s48 : invertNextLongLow48(f0low)) {
                if (matches(s48, all)) found.add(s48);
            }
        }
    }

    // ---------------------------------------------------------------- search
    static int X(int L) {
        return (int) (((((long) L * AL + 11) >>> 24) + (long) L * AH) & MASK24);
    }

    static long keyOf(long worldSeed, boolean roof) {
        long f1 = factoryF1(factoryF0(worldSeed), roof ? ROOF_NAME : FLOOR_NAME);
        return (f1 ^ A) & MASK48;
    }

    /*
     * Speed trick: the lowest B bits of KL barely change X(). For L in an aligned block of 2^B values,
     *     X(Lb + j) - X(Lb) is in [0, EMAX]   with EMAX = (2^B - 1) * (AH + 1)
     * so we search once per block of 2^B values of KL, with every cell interval widened by EMAX
     * (a necessary condition), then re-test the 2^B exact KL values only for the rare survivors.
     */
    static final int B = 8, BLOCK = 1 << B, BMASK = BLOCK - 1;
    static final int EMAX = BMASK * (AH + 1);

    /** Scans KL in [klFrom, klTo) for keys satisfying every cell of one surface; resolves + verifies hits. */
    static Set<Long> search(List<Cell> surface, boolean roof, List<Cell> all, int klFrom, int klTo,
                            int threads, boolean progress) throws InterruptedException {
        List<Cell> cs = new ArrayList<>(surface);
        cs.sort(Comparator.comparingInt(c -> c.w));           // most selective cell leads
        final int n = cs.size();
        final int[] gL = new int[n], gH = new int[n], lo = new int[n], w = new int[n], loW = new int[n], wW = new int[n];
        for (int i = 0; i < n; i++) {
            Cell c = cs.get(i);
            gL[i] = c.gL; gH[i] = c.gH; lo[i] = c.lo; w[i] = c.w;
            loW[i] = (c.lo - EMAX) & MASK24;                  // widened interval [lo - EMAX, hi), cyclic
            wW[i] = Math.min(c.w + EMAX, 1 << 24);
        }

        final Set<Long> found = new ConcurrentSkipListSet<>();
        final AtomicLong keyHits = new AtomicLong();
        final int bFrom = klFrom >>> B, bTo = (klTo + BLOCK - 1) >>> B;
        final AtomicInteger next = new AtomicInteger(bFrom);
        final long t0 = System.nanoTime();
        Hits.set(roof, all, found, keyHits, null);

        Runnable worker = () -> {
            int[] cb = new int[n];
            int[] cx = new int[n * BLOCK];
            while (true) {
                int blk = next.getAndIncrement();
                if (blk >= bTo) return;
                int klBlock = blk << B;
                for (int i = 0; i < n; i++) {
                    cb[i] = X((gL[i] & ~BMASK) ^ klBlock);
                    for (int d = 0; d < BLOCK; d++) cx[i * BLOCK + d] = X(gL[i] ^ (klBlock | d));
                }
                scan(klBlock, cb, cx, gH, lo, w, loW, wW, n, klFrom, klTo);
            }
        };

        Thread[] ts = new Thread[threads];
        for (int i = 0; i < threads; i++) { ts[i] = new Thread(worker, "w" + i); ts[i].start(); }
        long total = (long) bTo - bFrom;
        long lastPrint = System.nanoTime();
        while (true) {
            boolean alive = false;
            for (Thread t : ts) alive |= t.isAlive();
            if (!alive) break;
            Thread.sleep(100);
            if (progress && System.nanoTime() - lastPrint > 10_000_000_000L) {
                lastPrint = System.nanoTime();
                long done = Math.min(total, (long) next.get() - bFrom);
                double frac = (double) done / total;
                double el = (System.nanoTime() - t0) / 1e9;
                System.err.printf("  %.2f%%  elapsed %s  eta %s  key hits %d  seeds %d%n", frac * 100, fmt(el),
                        frac > 0 ? fmt(el / frac - el) : "?", keyHits.get(), found.size());
            }
        }
        return found;
    }

    static String fmt(double s) {
        long t = (long) s;
        return String.format("%dh%02dm%02ds", t / 3600, (t / 60) % 60, t % 60);
    }

    /** Hot loop for one block of 2^B KL values. */
    static void scan(int klBlock, int[] cb, int[] cx, int[] gH, int[] lo, int[] w, int[] loW, int[] wW,
                     int n, int klFrom, int klTo) {
        final int w0 = wW[0], g0 = gH[0];
        int y = (AL_INV * (loW[0] - cb[0])) & MASK24;             // Y when the lead cell's base value = loW[0]
        if (n < 5) {
            for (int t = 0; t < w0; t++, y = (y + AL_INV) & MASK24) {
                int kh = g0 ^ y;
                boolean ok = true;
                for (int i = 1; i < n; i++) {
                    int d = ((cb[i] + AL * (gH[i] ^ kh)) - loW[i]) & MASK24;
                    if (d >= wW[i]) { ok = false; break; }
                }
                if (ok) expand(klBlock, kh, cx, gH, lo, w, n, klFrom, klTo);
            }
            return;
        }
        // 4 cells tested branch-free (a failing cell makes its term negative), then one rare branch
        final int c1 = cb[1], g1 = gH[1], l1 = loW[1], m1 = wW[1] - 1;
        final int c2 = cb[2], g2 = gH[2], l2 = loW[2], m2 = wW[2] - 1;
        final int c3 = cb[3], g3 = gH[3], l3 = loW[3], m3 = wW[3] - 1;
        final int c4 = cb[4], g4 = gH[4], l4 = loW[4], m4 = wW[4] - 1;
        for (int t = 0; t < w0; t++, y = (y + AL_INV) & MASK24) {
            int kh = g0 ^ y;
            int d1 = ((c1 + AL * (g1 ^ kh)) - l1) & MASK24;
            int d2 = ((c2 + AL * (g2 ^ kh)) - l2) & MASK24;
            int d3 = ((c3 + AL * (g3 ^ kh)) - l3) & MASK24;
            int d4 = ((c4 + AL * (g4 ^ kh)) - l4) & MASK24;
            if (((m1 - d1) | (m2 - d2) | (m3 - d3) | (m4 - d4)) < 0) continue;
            boolean ok = true;
            for (int i = 5; i < n; i++) {
                int d = ((cb[i] + AL * (gH[i] ^ kh)) - loW[i]) & MASK24;
                if (d >= wW[i]) { ok = false; break; }
            }
            if (ok) expand(klBlock, kh, cx, gH, lo, w, n, klFrom, klTo);
        }
    }

    /** Exact test of every KL in a block for one surviving KH. */
    static void expand(int klBlock, int kh, int[] cx, int[] gH, int[] lo, int[] w, int n, int klFrom, int klTo) {
        for (int d = 0; d < BLOCK; d++) {
            int kl = klBlock | d;
            if (kl < klFrom || kl >= klTo) continue;
            boolean ok = true;
            for (int i = 0; i < n; i++) {
                int v = (cx[i * BLOCK + d] + AL * (gH[i] ^ kh)) & MASK24;
                if (Integer.compareUnsigned(v - lo[i], w[i]) >= 0) { ok = false; break; }
            }
            if (ok) hit(((long) kh << 24) | kl);
        }
    }

    /** Holder so the hot loop can call a static method without capturing lambdas. */
    static final class Hits {
        static boolean roof; static List<Cell> all; static Set<Long> found; static AtomicLong count; static Set<Long> keysOnly;
        static void set(boolean r, List<Cell> a, Set<Long> f, AtomicLong c, Set<Long> k) { roof = r; all = a; found = f; count = c; keysOnly = k; }
    }
    static void hit(long key48) {
        Hits.count.incrementAndGet();
        if (Hits.keysOnly != null) { Hits.keysOnly.add(key48); return; }
        resolveKey(key48, Hits.roof, Hits.all, Hits.found);
    }

    /** Reference (slow, exact) search of ONE KL value, used by the self-test to check the fast path. */
    static Set<Long> exactKeysForKL(List<Cell> surface, int kl) {
        List<Cell> cs = new ArrayList<>(surface);
        cs.sort(Comparator.comparingInt(c -> c.w));
        Set<Long> out = new TreeSet<>();
        Cell lead = cs.get(0);
        int c0 = X(lead.gL ^ kl);
        int y = (AL_INV * (lead.lo - c0)) & MASK24;
        for (int t = 0; t < lead.w; t++, y = (y + AL_INV) & MASK24) {
            int kh = lead.gH ^ y;
            boolean ok = true;
            for (int i = 1; i < cs.size() && ok; i++) {
                Cell c = cs.get(i);
                int v = (X(c.gL ^ kl) + AL * (c.gH ^ kh)) & MASK24;
                ok = Integer.compareUnsigned(v - c.lo, c.w) < 0;
            }
            if (ok) out.add(((long) kh << 24) | kl);
        }
        return out;
    }

    // ---------------------------------------------------------------- output helpers
    static void printSeeds(Set<Long> s48s) {
        if (s48s.isEmpty()) { System.out.println("No seed matched. Check coordinates, or the data may be from a modified world."); return; }
        for (long s48 : s48s) {
            System.out.println("\nSTRUCTURE SEED (low 48 bits): " + s48 + "   (0x" + Long.toHexString(s48) + ")");
            System.out.println("  The top 16 bits of the world seed cannot be seen in Nether bedrock; 65,536 world seeds share this.");
            long asPositive = s48, asNegative = s48 - (1L << 48);
            System.out.println("  If the seed was typed as a number under ~2.8e14:   " + asPositive + "  or  " + asNegative);
            long[] r = invertNextLongLow48(s48);
            for (long a0xA : r) {
                // reconstruct the full nextLong() output for this state
                long s = (a0xA ^ A) & MASK48;
                s = (s * A + C) & MASK48; int hi = (int) (s >> 16);
                s = (s * A + C) & MASK48; int lo = (int) (s >> 16);
                long full = ((long) hi << 32) + lo;
                System.out.println("  If the seed box was left blank (random seed):      " + full);
            }
        }
        System.out.println("\nVerify candidates with `/seed` in-game, or compare a Nether/Overworld map (e.g. Chunkbase) to your world.");
    }

    // ---------------------------------------------------------------- modes
    static void crack(String file, int threads, int klFrom, int klTo) throws Exception {
        List<Cell> all = readCells(file);
        List<Cell> floor = new ArrayList<>(), roof = new ArrayList<>();
        double fb = 0, rb = 0;
        for (Cell c : all) { if (c.roof) { roof.add(c); rb += c.bits(); } else { floor.add(c); fb += c.bits(); } }
        System.out.printf("Cells: %d floor (%.1f bits), %d roof (%.1f bits), total %.1f bits of the 48 needed.%n",
                floor.size(), fb, roof.size(), rb, fb + rb);
        double spurious = Math.pow(2, 48 - (fb + rb));
        if (fb + rb < 48) System.out.printf("WARNING: under 48 bits - expect roughly %.0f matching seeds. Add more cells.%n", spurious);
        else System.out.printf("Expected number of false matches: about %.4f%n", spurious);
        if (floor.isEmpty() && roof.isEmpty()) throw new IllegalArgumentException("no usable cells");
        boolean searchRoof = floor.isEmpty() || (!roof.isEmpty() && rb > fb);
        List<Cell> surf = searchRoof ? roof : floor;
        int lead = Collections.min(surf, Comparator.comparingInt(c -> c.w)).w;
        System.out.printf("Searching the %s (%d cells), ~%.2e inner steps, %d threads.%n",
                searchRoof ? "roof" : "floor", surf.size(), (double) (klTo - klFrom) * lead, threads);
        Set<Long> res = search(surf, searchRoof, all, klFrom, klTo, threads, true);
        printSeeds(res);
    }

    static void predict(long seed, int x0, int z0) {
        long f0 = factoryF0(seed);
        long f1Floor = factoryF1(f0, FLOOR_NAME), f1Roof = factoryF1(f0, ROOF_NAME);
        for (int layer = 0; layer < 2; layer++) {
            boolean roof = layer == 1;
            int y = roof ? 123 : 4;
            System.out.println("y=" + y + " (" + (roof ? "roof" : "floor") + ")   '#' = bedrock, '.' = not bedrock   x " + x0 + ".." + (x0 + 15) + " (left->right), z " + z0 + ".." + (z0 + 15) + " (top->bottom)");
            for (int z = z0; z < z0 + 16; z++) {
                StringBuilder sb = new StringBuilder();
                for (int x = x0; x < x0 + 16; x++) sb.append(isBedrock(roof, y, cellK(roof ? f1Roof : f1Floor, x, y, z)) ? '#' : '.');
                System.out.println(sb);
            }
            System.out.println();
        }
    }

    /** Writes 12 floor + 12 roof bedrock cells (y=4 / y=123) for a known seed, to test the cracker. */
    static void sample(long seed, String file) throws IOException {
        Random rnd = new Random(seed);
        long f0 = factoryF0(seed);
        long f1Floor = factoryF1(f0, FLOOR_NAME), f1Roof = factoryF1(f0, ROOF_NAME);
        StringBuilder sb = new StringBuilder("# x y z   (all bedrock)\n");
        for (int layer = 0; layer < 2; layer++) {
            boolean r = layer == 1; int y = r ? 123 : 4, have = 0;
            Set<String> used = new HashSet<>();
            while (have < 12) {
                int x = rnd.nextInt(48) - 24, z = rnd.nextInt(48) - 24;
                if (!used.add(x + "," + z)) continue;
                if (isBedrock(r, y, cellK(r ? f1Roof : f1Floor, x, y, z))) { sb.append(x + " " + y + " " + z + "\n"); have++; }
            }
        }
        Files.write(Paths.get(file), sb.toString().getBytes());
        System.out.println("wrote " + file);
    }

    static void check(long seed, String file) throws IOException {
        List<Cell> cells = readCells(file);
        long f0 = factoryF0(seed);
        long f1Floor = factoryF1(f0, FLOOR_NAME), f1Roof = factoryF1(f0, ROOF_NAME);
        int bad = 0;
        for (Cell c : cells) {
            boolean pred = isBedrock(c.roof, c.y, cellK(c.roof ? f1Roof : f1Floor, c.x, c.y, c.z));
            if (pred != c.bedrock) { bad++; System.out.println("MISMATCH at " + c + "  (seed predicts " + (pred ? "bedrock" : "not bedrock") + ")"); }
        }
        System.out.println(bad == 0 ? "All " + cells.size() + " cells match seed " + seed : bad + " of " + cells.size() + " cells do NOT match.");
    }

    /** Test helper: run the fast scan on one thread, collecting raw keys instead of resolving seeds. */
    static void runKeysOnly(List<Cell> surface, int klFrom, int klTo) {
        List<Cell> cs = new ArrayList<>(surface);
        cs.sort(Comparator.comparingInt(c -> c.w));
        int n = cs.size();
        int[] gL = new int[n], gH = new int[n], lo = new int[n], w = new int[n], loW = new int[n], wW = new int[n];
        for (int i = 0; i < n; i++) {
            Cell c = cs.get(i);
            gL[i] = c.gL; gH[i] = c.gH; lo[i] = c.lo; w[i] = c.w;
            loW[i] = (c.lo - EMAX) & MASK24; wW[i] = Math.min(c.w + EMAX, 1 << 24);
        }
        int[] cb = new int[n], cx = new int[n * BLOCK];
        for (int blk = klFrom >>> B; blk < (klTo + BLOCK - 1) >>> B; blk++) {
            int klBlock = blk << B;
            for (int i = 0; i < n; i++) {
                cb[i] = X((gL[i] & ~BMASK) ^ klBlock);
                for (int d = 0; d < BLOCK; d++) cx[i * BLOCK + d] = X(gL[i] ^ (klBlock | d));
            }
            scan(klBlock, cb, cx, gH, lo, w, loW, wW, n, klFrom, klTo);
        }
    }

    static void selftest() throws Exception {
        Random rnd = new Random(12345);
        System.out.println("[1] X() formula and key model vs. direct LCG");
        for (int trial = 0; trial < 2000; trial++) {
            long seed = rnd.nextLong();
            long key = keyOf(seed, trial % 2 == 0);
            int x = rnd.nextInt(60000000) - 30000000, z = rnd.nextInt(60000000) - 30000000, y = 1 + rnd.nextInt(4);
            long f1 = factoryF1(factoryF0(seed), trial % 2 == 0 ? ROOF_NAME : FLOOR_NAME);
            int kDirect = cellK(f1, x, y, z);
            long g = mthGetSeed(x, y, z) & MASK48;
            int kl = (int) (key & MASK24), kh = (int) (key >>> 24);
            int kFormula = (X((int) (g & MASK24) ^ kl) + AL * ((int) (g >>> 24) ^ kh)) & MASK24;
            // keyOf uses the matching name for 'roof' flag; reproduce it the same way above
            if (kDirect != kFormula) throw new AssertionError("X formula mismatch");
        }
        System.out.println("    ok");

        System.out.println("[2] nextLong inversion round trip");
        for (int trial = 0; trial < 200; trial++) {
            long seed = rnd.nextLong();
            long nl = legacyNextLong(seed);
            long[] inv = invertNextLongLow48(nl & MASK48);
            boolean hit = false;
            for (long s : inv) hit |= (s == (seed & MASK48));
            if (!hit) throw new AssertionError("inversion lost the seed");
        }
        System.out.println("    ok");

        System.out.println("[3] end-to-end: simulated world, 12 floor + 12 roof bedrock cells, search window around the truth");
        long world = 0x1234_5678_9ABC_DEF0L ^ rnd.nextLong();
        long s48 = world & MASK48;
        long f0 = factoryF0(world);
        long f1Floor = factoryF1(f0, FLOOR_NAME), f1Roof = factoryF1(f0, ROOF_NAME);
        List<Cell> all = new ArrayList<>(), floor = new ArrayList<>(), roof = new ArrayList<>();
        for (int layer = 0; layer < 2 && true; layer++) {
            boolean r = layer == 1;
            int y = r ? 123 : 4, have = 0;
            while (have < 12) {
                int x = rnd.nextInt(64) - 32, z = rnd.nextInt(64) - 32;
                if (!isBedrock(r, y, cellK(r ? f1Roof : f1Floor, x, y, z))) continue;
                Cell c = new Cell(x, y, z, true);
                all.add(c); (r ? roof : floor).add(c); have++;
            }
        }
        if (!matches(world, all)) throw new AssertionError("forward model disagrees with itself");
        int klTrue = (int) (keyOf(world, false) & MASK24);
        int from = Math.max(0, klTrue - 2000), to = Math.min(1 << 24, klTrue + 2000);
        long t0 = System.nanoTime();
        Set<Long> res = search(floor, false, all, from, to, Math.max(1, Runtime.getRuntime().availableProcessors()), false);
        System.out.printf("    searched %d KL values in %.1fs; true structure seed %s found: %s (candidates: %d)%n",
                to - from, (System.nanoTime() - t0) / 1e9, s48, res.contains(s48), res.size());
        if (!res.contains(s48)) throw new AssertionError("true seed not recovered");
        for (long other : res)
            if ((factoryF0(other) & MASK48) != (factoryF0(s48) & MASK48))
                throw new AssertionError("extra candidate is not a genuine twin");
        System.out.println("    all candidates share the same Nether bedrock fork (genuinely indistinguishable)");

        System.out.println("[4] fast block search finds exactly the same keys as the slow exact search");
        // 4 consecutive blocks' worth of KL values would be too slow exactly; check 24 KL values around the truth
        // (each exact KL costs ~3.4M steps) against the fast path restricted to the same KL values.
        int f2 = klTrue - 12, t2 = klTrue + 12;
        Set<Long> fastKeys = new ConcurrentSkipListSet<>();
        Hits.set(false, all, new ConcurrentSkipListSet<>(), new AtomicLong(), fastKeys);
        runKeysOnly(floor, f2, t2);
        Set<Long> slowKeys = new TreeSet<>();
        for (int kl = f2; kl < t2; kl++) slowKeys.addAll(exactKeysForKL(floor, kl));
        System.out.println("    fast keys: " + fastKeys.size() + ", exact keys: " + slowKeys.size());
        if (!fastKeys.equals(slowKeys)) throw new AssertionError("fast path differs from exact search");
        if (!slowKeys.contains(keyOf(world, false))) throw new AssertionError("true key missing");
        int f3 = (klTrue + 7_000_000) & MASK24, t3 = f3 + 6;
        Set<Long> fastFar = new ConcurrentSkipListSet<>();
        Hits.set(false, all, new ConcurrentSkipListSet<>(), new AtomicLong(), fastFar);
        runKeysOnly(floor, f3, t3);
        Set<Long> slowFar = new TreeSet<>();
        for (int kl = f3; kl < t3; kl++) slowFar.addAll(exactKeysForKL(floor, kl));
        System.out.println("    far window: fast keys " + fastFar.size() + ", exact keys " + slowFar.size());
        if (!fastFar.equals(slowFar)) throw new AssertionError("fast path differs from exact search (far window)");
        System.out.println("    ok");
        printSeeds(res);
        System.out.println("\nSELFTEST PASSED");
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 0) { System.out.println("modes: crack | predict | check | selftest  (see header comment)"); return; }
        switch (args[0]) {
            case "crack": {
                int threads = Runtime.getRuntime().availableProcessors(), from = 0, to = 1 << 24;
                for (int i = 2; i < args.length; i++) {
                    if (args[i].equals("--threads")) threads = Integer.parseInt(args[++i]);
                    else if (args[i].equals("--kl-from")) from = Integer.parseInt(args[++i]);
                    else if (args[i].equals("--kl-to")) to = Integer.parseInt(args[++i]);
                }
                crack(args[1], threads, from, to);
                break;
            }
            case "predict": predict(Long.parseLong(args[1]), Integer.parseInt(args[2]), Integer.parseInt(args[3])); break;
            case "where": { long s = Long.parseLong(args[1]);
                System.out.println("floor KL=" + (keyOf(s, false) & MASK24) + "  roof KL=" + (keyOf(s, true) & MASK24)); break; }
            case "sample": sample(Long.parseLong(args[1]), args[2]); break;
            case "check": check(Long.parseLong(args[1]), args[2]); break;
            case "selftest": selftest(); break;
            default: System.out.println("unknown mode");
        }
    }
}
