#include "tts_sample_audio_inputs.glsl"

const uint tileWidth = 8;
const uint laneCount = 128;
const uint scoreCount = tileWidth * laneCount;
shared uint sortScratch[scoreCount];
#if defined(REPETITION)
shared float adjusted[scoreCount];
#endif
shared float blockEnds[laneCount];
shared float groupTotals[4];
shared uint cutoffBlock;
shared uint selectBlock;
shared uint lastInCutoff;
shared float mass;
shared float target;
shared uint prediction;
shared float peak;

#if defined(REPETITION)
float adjustedScore(float raw, uint id) {
    float score = halfRound(raw);
    const uint word = sampling.seen[p.slot * 32u + (id >> 5u)];
    if ((word & (1u << (id & 31u))) != 0u) {
        const float penalty = sampling.penalty;
        score = score < 0.0 ? score * penalty : score / penalty;
    }
    return score;
}

uint compactRank(float score, uint id) {
    const uint bits = floatBitsToUint(score);
    const uint magnitude = bits & 0x7fffffffu;
    if ((magnitude & 0x7f800000u) == 0x7f800000u) return 0u;

    // Every original binary16 score lands exactly on one boundary.
    // The sticky bit distinguishes scores inside that boundary interval.
    const uint magnitudeKey = ((magnitude >> 11u) << 1u) | uint((magnitude & 2047u) != 0u);
    const uint order = (bits & 0x80000000u) != 0u ? 0x200000u - magnitudeKey : 0x200000u + magnitudeKey;
    return (order << 10u) | (1023u - id);
}

uint tokenID(uint key) {
    return key != 0u ? 1023u - (key & 1023u) : 0xffffffffu;
}

float keyScore(uint key) {
    return adjusted[tokenID(key)];
}
#else
float keyScore(uint key) {
    const uint ordered = key >> 10u;
    const uint bits = (ordered & 0x8000u) != 0u ? ordered ^ 32768u : ordered ^ 65535u;
    return unpackHalf2x16(bits).x;
}

uint tokenID(uint key) {
    return key != 0u ? 1023u - (key & 1023u) : 0xffffffffu;
}
#endif

void orderKeys(uint lane, inout uint keys[tileWidth]) {
    // Descending bitonic network. Contiguous blocks of eight keys stay in
    // registers, and only exchanges across subgroups use shared memory.
    for (uint step = 2u; step <= scoreCount; step <<= 1u) {
        const bool descending = ((lane * tileWidth) & step) == 0u;
        for (uint distance = step >> 1u; distance >= tileWidth; distance >>= 1u) {
            const uint delta = distance / tileWidth;
            const bool high = descending == ((lane & delta) == 0u);
            if (delta >= 32u) {
                [[unroll]] for (uint i = 0u; i < tileWidth; ++i) {
                    sortScratch[i * laneCount + lane] = keys[i];
                }
                barrier();
                const uint otherLane = lane ^ delta;
                [[unroll]] for (uint i = 0u; i < tileWidth; ++i) {
                    const uint other = sortScratch[i * laneCount + otherLane];
                    keys[i] = high ? max(keys[i], other) : min(keys[i], other);
                }
                barrier();
            } else {
                [[unroll]] for (uint i = 0u; i < tileWidth; ++i) {
                    const uint other = subgroupShuffleXor(keys[i], delta);
                    keys[i] = high ? max(keys[i], other) : min(keys[i], other);
                }
            }
        }
        [[unroll]] for (uint distance = 4u; distance > 0u; distance >>= 1) {
            if (distance >= step) continue;
            [[unroll]] for (uint pair = 0u; pair < tileWidth / 2u; ++pair) {
                const uint r = pair & (distance - 1u);
                const uint left = ((pair - r) << 1u) + r;
                const uint right = left + distance;
                const uint hi = max(keys[left], keys[right]);
                const uint lo = min(keys[left], keys[right]);
                const bool wanted = (((lane * tileWidth) + left) & step) == 0u;
                keys[left] = wanted ? hi : lo;
                keys[right] = wanted ? lo : hi;
            }
        }
    }
}
uint findBlock(float cutoff, uint last, bool strictlyAbove) {
    uint first = 0u;
    while (first < last) {
        const uint mid = (first + last) >> 1u;
        const float end = blockEnds[mid];
        if (strictlyAbove ? end <= cutoff : end < cutoff) first = mid + 1u;
        else last = mid;
    }
    return first;
}

void main() {
    // Block ranges are assigned by subgroup and lane, independently of the
    // implementation's mapping from local invocation indices to subgroups.
    uint lane = gl_SubgroupID * 32u + gl_SubgroupInvocationID;
    if (lane == 0u) archived[p.slot * 1025u + 1024u] = logits[1024u];
    uint keys[tileWidth];
    [[unroll]] for (uint i = 0u; i < tileWidth; ++i) {
        const uint id = lane + laneCount * i;
        const float raw = logits[id];
        archived[p.slot * 1025u + id] = raw;
#if defined(REPETITION)
        const float score = adjustedScore(raw, id);
        adjusted[id] = score;
        keys[i] = compactRank(score, id);
#else
        keys[i] = rankKey(raw, id);
#endif
    }
    orderKeys(lane, keys);
    if (lane == 0u) peak = keys[0] != 0u ? keyScore(keys[0]) : 0.0;
    barrier();

    // Apply top-k to the sorted ranks before computing any top-p mass.
    const uint limit = sampling.topK == 0u ? scoreCount : min(sampling.topK, scoreCount);
    const uint lastLane = (limit - 1u) / tileWidth;
    float block = 0.0;
    float prefix[tileWidth];
    const float temperature = sampling.temperature;
    [[unroll]] for (uint i = 0u; i < tileWidth; ++i) {
        if (lane * tileWidth + i < limit && keys[i] != 0u) block += exp((keyScore(keys[i]) - peak) / temperature);
        prefix[i] = block;
    }
    // FP32 prefix grouping is provisional. The host verifies each draw
    // against the original ordered FP64 sampler before committing a frame.
    const float inclusive = subgroupInclusiveAdd(block);
    if (gl_SubgroupInvocationID == 31u) groupTotals[gl_SubgroupID] = inclusive;
    barrier();
    float beforeGroup = 0.0;
    for (uint s = 0u; s < gl_SubgroupID; ++s) beforeGroup += groupTotals[s];
    blockEnds[lane] = beforeGroup + inclusive;
    barrier();

    const float cutoff = sampling.topP * blockEnds[laneCount - 1u];
    if (lane == 0u) cutoffBlock = findBlock(cutoff, lastLane, false);
    barrier();
    const float beforeBlock = lane == 0u ? 0.0 : blockEnds[lane - 1u];
    if (lane == cutoffBlock) {
        uint last = 0u;
        const uint lastEligible = min(tileWidth - 1u, limit - 1u - lane * tileWidth);
        while (last < lastEligible && beforeBlock + prefix[last] < cutoff) ++last;
        lastInCutoff = last;
        mass = beforeBlock + prefix[last];
    }
    barrier();

    if (lane == 0u) {
        const uvec2 draw = sampling.draws[p.slot];
        const float uniformValue = float(draw.y) * exp2(-21.0) + float(draw.x) * exp2(-53.0);
        target = uniformValue * mass;
        selectBlock = findBlock(target, cutoffBlock, true);
    }
    barrier();
    if (lane == selectBlock) {
        const uint last = lane == cutoffBlock ? lastInCutoff : tileWidth - 1u;
        uint end = 0u;
        while (end < last && beforeBlock + prefix[end] <= target) ++end;
        const uint token = tokenID(keys[end]);
        tokens[p.slot] = token;
        prediction = token < 1024u ? token : 0u;
    }
    barrier();
    if (p.width == 0u) return;
    uint token = prediction;
#include "tts_audio_feedback.glsl"
}
