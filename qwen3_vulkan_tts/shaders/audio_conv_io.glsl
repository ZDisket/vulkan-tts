ivec2 source_position(ivec2 output_pos, ivec2 kernel_pos) {
    ivec2 stride = ivec2(p.stride_x, p.stride_y);
    ivec2 pad = ivec2(p.pad_x, p.pad_y);
    ivec2 dilated = kernel_pos * ivec2(p.dilation_x, p.dilation_y);
    if (p.transpose == 0) return output_pos * stride - pad + dilated;
    return (output_pos + pad - dilated) / stride;
}

float load_input(ivec2 pos, int channel) {
    int row = pos.y - p.input_first_y;
    if (row < 0 || row >= p.input_height || pos.x < 0 || pos.x >= p.input_width) return 0.0;
    return input_data[(row * p.input_width + pos.x) * p.input_channels + channel];
}
