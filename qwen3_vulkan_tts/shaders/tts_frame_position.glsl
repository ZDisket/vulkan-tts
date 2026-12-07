#ifdef MOSS_POSITION_BINDING
layout(set = 0, binding = MOSS_POSITION_BINDING, std430) readonly buffer FrameInput { uint frameWords[]; };
// A single global frame occupies the first 2,048 words of the input scratch.
#define FRAME_START frameWords[2048]
#else
#define FRAME_START p.start
#endif
