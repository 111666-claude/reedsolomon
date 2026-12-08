package reedsolomon

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"testing"
)

// verifiedEncoderAPI combines the base encoder API with the Extensions
// interface that exposes ReconstructVerified.
type verifiedEncoderAPI interface {
	Encoder
	Extensions
}

// verifiedEncoder returns an encoder exposing ReconstructVerified.
func verifiedEncoder(t *testing.T, dataShards, parityShards int, opts ...Option) verifiedEncoderAPI {
	t.Helper()
	enc, err := New(dataShards, parityShards, opts...)
	if err != nil {
		t.Fatal(err)
	}
	ext, ok := enc.(verifiedEncoderAPI)
	if !ok {
		t.Fatal("encoder does not implement Extensions")
	}
	return ext
}

// shardDigests returns the SHA-256 digest of every shard.
func shardDigests(shards [][]byte) [][]byte {
	digests := make([][]byte, len(shards))
	for i, shard := range shards {
		sum := sha256.Sum256(shard)
		digests[i] = sum[:]
	}
	return digests
}

// cloneShards deep-copies a shard set, preserving nil entries.
func cloneShards(shards [][]byte) [][]byte {
	out := make([][]byte, len(shards))
	for i, shard := range shards {
		if shard != nil {
			out[i] = append([]byte(nil), shard...)
		}
	}
	return out
}

// makeVerifiedShards creates a 3+2 encoded set of 4-byte shards.
func makeVerifiedShards(t *testing.T) (verifiedEncoderAPI, [][]byte, [][]byte) {
	t.Helper()
	enc := verifiedEncoder(t, 3, 2)
	shards := [][]byte{
		[]byte("AAAA"),
		[]byte("BBBB"),
		[]byte("CCCC"),
		make([]byte, 4),
		make([]byte, 4),
	}
	if err := enc.Encode(shards); err != nil {
		t.Fatal(err)
	}
	ok, err := enc.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("Verify after Encode: %v, %v", ok, err)
	}
	return enc, shards, shardDigests(shards)
}

// TestReconstructVerifiedBitFlip checks that a silent bit flip in a data
// shard is invisible to Reconstruct (no shard is missing), but is detected
// and repaired by ReconstructVerified.
func TestReconstructVerifiedBitFlip(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)
	orig := cloneShards(shards)

	// Flip the first byte of data shard 0. Length is unchanged.
	shards[0][0] ^= 0xff

	// Old API: Verify fails, Reconstruct is a no-op and returns nil.
	ok, err := enc.Verify(shards)
	if err != nil {
		t.Fatal(err)
	}
	if ok {
		t.Fatal("Verify should be false after bit flip")
	}
	if err := enc.Reconstruct(shards); err != nil {
		t.Fatalf("Reconstruct should return nil, got %v", err)
	}
	if bytes.Equal(shards[0], orig[0]) {
		t.Fatal("Reconstruct should not have repaired the corrupted shard")
	}

	// New entry point restores the original bytes.
	if err := enc.ReconstructVerified(shards, digests); err != nil {
		t.Fatalf("ReconstructVerified: %v", err)
	}
	if !bytes.Equal(shards[0], orig[0]) {
		t.Fatalf("shard 0 = %q, want %q", shards[0], orig[0])
	}
	for i := range shards {
		sum := sha256.Sum256(shards[i])
		if !bytes.Equal(sum[:], digests[i]) {
			t.Fatalf("shard %d digest mismatch after ReconstructVerified", i)
		}
	}
	ok, err = enc.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("Verify after ReconstructVerified: %v, %v", ok, err)
	}
}

// TestReconstructVerifiedTwoBad checks recovery at the redundancy limit:
// two corrupted shards with two parity shards.
func TestReconstructVerifiedTwoBad(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)
	orig := cloneShards(shards)

	// Corrupt one data shard and one parity shard.
	shards[1][0] ^= 0xff
	shards[3][2] ^= 0x0f

	if err := enc.ReconstructVerified(shards, digests); err != nil {
		t.Fatalf("ReconstructVerified: %v", err)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], orig[i]) {
			t.Fatalf("shard %d = %v, want %v", i, shards[i], orig[i])
		}
	}
	ok, err := enc.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("Verify after ReconstructVerified: %v, %v", ok, err)
	}
}

// TestReconstructVerifiedCorruptAndMissing checks recovery of one corrupted
// shard plus one missing shard.
func TestReconstructVerifiedCorruptAndMissing(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)
	orig := cloneShards(shards)

	shards[0][3] ^= 0xa5
	shards[4] = nil

	if err := enc.ReconstructVerified(shards, digests); err != nil {
		t.Fatalf("ReconstructVerified: %v", err)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], orig[i]) {
			t.Fatalf("shard %d = %v, want %v", i, shards[i], orig[i])
		}
	}
	ok, err := enc.Verify(shards)
	if err != nil || !ok {
		t.Fatalf("Verify after ReconstructVerified: %v, %v", ok, err)
	}
}

// TestReconstructVerifiedTooManyBad checks that exceeding the redundancy
// returns an explicit error and leaves the input untouched.
func TestReconstructVerifiedTooManyBad(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)

	// Corrupt three shards: more than the two parity shards can cover.
	shards[0][0] ^= 0xff
	shards[2][1] ^= 0xff
	shards[3][3] ^= 0xff
	before := cloneShards(shards)

	err := enc.ReconstructVerified(shards, digests)
	if !errors.Is(err, ErrTooManyCorruptShards) {
		t.Fatalf("expected ErrTooManyCorruptShards, got %v", err)
	}
	// The input must not be half-reconstructed.
	for i := range shards {
		if !bytes.Equal(shards[i], before[i]) {
			t.Fatalf("shard %d was modified on failure: %v, want %v", i, shards[i], before[i])
		}
	}
}

// TestReconstructVerifiedTooManyMissing checks the same for missing shards.
func TestReconstructVerifiedTooManyMissing(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)

	shards[0] = nil
	shards[1] = nil
	shards[4] = nil
	before := cloneShards(shards)

	err := enc.ReconstructVerified(shards, digests)
	if !errors.Is(err, ErrTooManyCorruptShards) {
		t.Fatalf("expected ErrTooManyCorruptShards, got %v", err)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], before[i]) {
			t.Fatalf("shard %d was modified on failure", i)
		}
	}
}

// TestReconstructVerifiedIntact checks that an intact set is accepted as-is.
func TestReconstructVerifiedIntact(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)
	if err := enc.ReconstructVerified(shards, digests); err != nil {
		t.Fatalf("ReconstructVerified on intact set: %v", err)
	}
}

// TestReconstructVerifiedInvalidDigests checks digest count/length validation.
func TestReconstructVerifiedInvalidDigests(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)

	// Wrong number of digests.
	if err := enc.ReconstructVerified(shards, digests[:4]); !errors.Is(err, ErrInvalidDigests) {
		t.Fatalf("expected ErrInvalidDigests for short digest list, got %v", err)
	}
	if err := enc.ReconstructVerified(shards, append(digests, digests[0])); !errors.Is(err, ErrInvalidDigests) {
		t.Fatalf("expected ErrInvalidDigests for long digest list, got %v", err)
	}
	// Wrong digest length.
	bad := cloneShards(digests)
	bad[2] = bad[2][:16]
	if err := enc.ReconstructVerified(shards, bad); !errors.Is(err, ErrInvalidDigests) {
		t.Fatalf("expected ErrInvalidDigests for short digest, got %v", err)
	}
	bad = cloneShards(digests)
	bad[0] = nil
	if err := enc.ReconstructVerified(shards, bad); !errors.Is(err, ErrInvalidDigests) {
		t.Fatalf("expected ErrInvalidDigests for nil digest, got %v", err)
	}
	// Wrong shard count.
	if err := enc.ReconstructVerified(shards[:4], digests[:4]); !errors.Is(err, ErrTooFewShards) {
		t.Fatalf("expected ErrTooFewShards, got %v", err)
	}
}

// TestReconstructVerifiedUnevenShards checks that unequal shard sizes are
// rejected.
func TestReconstructVerifiedUnevenShards(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)
	shards[1] = []byte("BB")

	if err := enc.ReconstructVerified(shards, digests); !errors.Is(err, ErrShardSize) {
		t.Fatalf("expected ErrShardSize, got %v", err)
	}
}

// TestReconstructVerifiedWrongDigests checks that digests inconsistent with
// a valid encoding are reported and leave the input untouched.
func TestReconstructVerifiedWrongDigests(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)

	// Corrupt one shard, but also lie about another shard's digest.
	shards[0][0] ^= 0xff
	digests[1] = append([]byte(nil), digests[1]...)
	digests[1][0] ^= 0xff
	before := cloneShards(shards)

	err := enc.ReconstructVerified(shards, digests)
	if !errors.Is(err, ErrTooManyCorruptShards) && !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("expected ErrTooManyCorruptShards or ErrDigestMismatch, got %v", err)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], before[i]) {
			t.Fatalf("shard %d was modified on failure", i)
		}
	}
}

// TestReconstructVerifiedMissingDataShard checks basic recovery of a missing
// data shard through the verified entry point.
func TestReconstructVerifiedMissingDataShard(t *testing.T) {
	enc, shards, digests := makeVerifiedShards(t)
	orig := cloneShards(shards)

	shards[2] = nil
	if err := enc.ReconstructVerified(shards, digests); err != nil {
		t.Fatalf("ReconstructVerified: %v", err)
	}
	for i := range shards {
		if !bytes.Equal(shards[i], orig[i]) {
			t.Fatalf("shard %d = %v, want %v", i, shards[i], orig[i])
		}
	}
}

// TestReconstructVerifiedLeopard checks the verified entry point on the
// leopard backends as well.
func TestReconstructVerifiedLeopard(t *testing.T) {
	for _, opts := range [][]Option{
		{WithLeopardGF(true)},
		{WithLeopardGF16(true)},
	} {
		enc, err := New(3, 2, opts...)
		if err != nil {
			t.Fatal(err)
		}
		ext := enc.(Extensions)
		each := 64 // leopard requires shard sizes to be a multiple of 64
		shards := ext.AllocAligned(each)
		for i := 0; i < 3; i++ {
			for j := range shards[i] {
				shards[i][j] = byte(i*31 + j)
			}
		}
		if err := enc.Encode(shards); err != nil {
			t.Fatal(err)
		}
		digests := shardDigests(shards)
		orig := cloneShards(shards)

		shards[0][0] ^= 0xff
		shards[4] = nil

		if err := ext.ReconstructVerified(shards, digests); err != nil {
			t.Fatalf("ReconstructVerified: %v", err)
		}
		for i := range shards {
			if !bytes.Equal(shards[i], orig[i]) {
				t.Fatalf("shard %d mismatch after ReconstructVerified", i)
			}
		}
		ok, err := enc.Verify(shards)
		if err != nil || !ok {
			t.Fatalf("Verify after ReconstructVerified: %v, %v", ok, err)
		}
	}
}
