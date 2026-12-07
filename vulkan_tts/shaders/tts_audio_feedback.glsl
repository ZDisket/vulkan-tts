    uint start = token * p.width;
    if (p.format == 0u) {
        for (uint i = lane * 2u; i < p.width; i += 256u) {
            vec2 pair = unpackHalf2x16(embedding[(start + i) / 2u]);
            feedback[i] = pair.x;
            feedback[i + 1u] = pair.y;
        }
    } else if (p.format == 2u) {
        float scale = scales[token];
        for (uint i = lane * 4u; i < p.width; i += 512u) {
            int word = int(embedding[(start + i) / 4u]);
            feedback[i] = halfRound(scale * float(bitfieldExtract(word, 0, 8)));
            feedback[i + 1u] = halfRound(scale * float(bitfieldExtract(word, 8, 8)));
            feedback[i + 2u] = halfRound(scale * float(bitfieldExtract(word, 16, 8)));
            feedback[i + 3u] = halfRound(scale * float(bitfieldExtract(word, 24, 8)));
        }
    } else {
        for (uint i = lane; i < p.width; i += 128u) feedback[i] = uintBitsToFloat(embedding[start + i]);
    }
