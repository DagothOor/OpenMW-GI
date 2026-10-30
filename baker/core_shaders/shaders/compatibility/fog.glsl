// IGI: headroom.  The frame buffer is 8 bit: light above 1.0 (sun glints,
// lamps close up, waterfalls in the sun) would be cut off per channel.  The
// scene is drawn IGI_HEADROOM_EV darker (linear light times 2^-EV, i.e. the
// gamma-encoded colour times 2^(-EV/2.2)) and the InteriorGI eye adaptation
// (igi_exposure) brightens it back before the tone curve.  Must match
// uHeadroomEV in igi_exposure.omwfx and IGI_HEADROOM in the InteriorGI
// post shaders.  0.5325 = 2^(-2/2.2): 2 EV (4 times) of headroom.
#ifndef IGI_HEADROOM
#define IGI_HEADROOM 0.5325
#endif

#ifndef IGI_SIMTIME
#define IGI_SIMTIME 1
uniform float osg_SimulationTime;
#endif

#if @skyBlending
#include "lib/core/fragment.h.glsl"

uniform float skyBlendingStart;
#endif

vec4 applyFogAtDist(vec4 color, float euclideanDist, float linearDist, float far)
{
#if @radialFog
    float dist = euclideanDist;
#else
    float dist = abs(linearDist);
#endif
#if @exponentialFog
    float fogValue = 1.0 - exp(-2.0 * max(0.0, dist - gl_Fog.start/2.0) / (gl_Fog.end - gl_Fog.start/2.0));
#else
    float fogValue = clamp((dist - gl_Fog.start) * gl_Fog.scale, 0.0, 1.0);
#endif
    color.xyz *= IGI_HEADROOM;   // IGI: headroom (see top of the file)
#ifdef ADDITIVE_BLENDING
    color.xyz *= 1.0 - fogValue;
#else
    color.xyz = mix(color.xyz, gl_Fog.color.xyz * IGI_HEADROOM, fogValue);
#endif

    // IGI: dither before the 8-bit frame buffer quantizes the colour (the
    // scene is stored 2 EV dark, so its steps are stretched later): one step
    // of triangular noise, a new pattern every frame.  A pattern fixed on the
    // screen is seen as grain; a changing one averages out to a smooth ramp.
#ifndef ADDITIVE_BLENDING
    {
        vec2 igiFc = gl_FragCoord.xy + 5.588238 * mod(floor(osg_SimulationTime * 60.0), 64.0);
        float igiN1 = fract(52.9829189 * fract(dot(igiFc, vec2(0.06711056, 0.00583715))));
        float igiN2 = fract(52.9829189 * fract(dot(igiFc.yx + vec2(19.0, 47.0), vec2(0.06711056, 0.00583715))));
        color.xyz = max(color.xyz + vec3((igiN1 + igiN2 - 1.0) / 255.0), vec3(0.0));
    }
#endif

#if @skyBlending
    float fadeValue = clamp((far - dist) / (far - skyBlendingStart), 0.0, 1.0);
    fadeValue *= fadeValue;
#ifdef ADDITIVE_BLENDING
    color.xyz *= fadeValue;
#else
    color.xyz = mix(sampleSkyColor(gl_FragCoord.xy / screenRes), color.xyz, fadeValue);
#endif
#endif

    return color;
}

vec4 applyFogAtPos(vec4 color, vec3 pos, float far)
{
    return applyFogAtDist(color, length(pos), pos.z, far);
}
