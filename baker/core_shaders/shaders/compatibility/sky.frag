#version 120

#include "lib/sky/passes.glsl"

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

uniform int pass;
uniform float osg_SimulationTime;
// IGI: 0 = no full-screen sun glare overlay (see paintSunglare)
#define IGI_SUNGLARE_OVERLAY 0
uniform sampler2D diffuseMap;
uniform sampler2D maskMap;      // PASS_MOON
uniform float opacity;          // PASS_CLOUDS, PASS_ATMOSPHERE_NIGHT
uniform vec4 moonBlend;         // PASS_MOON
uniform vec4 atmosphereFade;    // PASS_MOON

varying vec2 diffuseMapUV;
varying vec4 passColor;

void paintAtmosphere(inout vec4 color)
{
    color = gl_FrontMaterial.emission;
    color.a *= passColor.a;
}

void paintAtmosphereNight(inout vec4 color)
{
    color = texture2D(diffuseMap, diffuseMapUV);
    color.a *= passColor.a * opacity;
}

void paintClouds(inout vec4 color)
{
    color = texture2D(diffuseMap, diffuseMapUV);
    color.a *= passColor.a * opacity;
    color.xyz = clamp(color.xyz * gl_FrontMaterial.emission.xyz, 0.0, 1.0);

    // ease transition between clear color and atmosphere/clouds
    color = mix(vec4(gl_Fog.color.xyz, color.a), color, passColor.a);
}

void paintMoon(inout vec4 color)
{
    vec4 phase = texture2D(diffuseMap, diffuseMapUV);
    vec4 mask = texture2D(maskMap, diffuseMapUV);

    // Morrowind does this in two passes

    // First pass: moon shadow, normal blending (src alpha, 1 - src alpha)
    // dst.rgb = mask.rgb * mask.a + dst.rgb * (1 - mask.a)
    // Second pass: moon phase, additive blending (src alpha, 1)
    // dst.rgb += phase.rgb * phase.a

    // The same is doable in a single pass through premultiplied alpha blending
    // color.rgb = mask.rgb * mask.a + phase.rgb * phase.a
    // color.a = mask.a
    // dst.rgb = color.rgb + dst.rgb * (1 - color.a)

    vec3 maskTinted = mask.rgb * atmosphereFade.rgb;
    float maskAlpha = mask.a * atmosphereFade.a;
    vec3 phaseTinted = phase.rgb * moonBlend.rgb;
    float phaseAlpha = phase.a * atmosphereFade.a;

    color.rgb = maskTinted * maskAlpha + phaseTinted * phaseAlpha;
    color.a = maskAlpha;
}

void paintSun(inout vec4 color)
{
    color = texture2D(diffuseMap, diffuseMapUV);
    color.a *= gl_FrontMaterial.diffuse.a;
}

void paintSunglare(inout vec4 color)
{
    color = gl_FrontMaterial.emission;
    color.a = gl_FrontMaterial.diffuse.a;
#if !IGI_SUNGLARE_OVERLAY
    // IGI: the engine lays a flat whitish veil over the whole screen when the
    // view faces the sun (alpha from how much of the sun is visible).  With
    // the headroom the veil is drawn 2 EV dark, so instead of blinding it greys
    // the picture out, and the eye adaptation then reacts to the veil, not to
    // the scene.  Looking into the sun is handled by the eye adaptation and
    // the tone curve (the sky near the sun clips to white), so the veil is off.
    color.a = 0.0;
#endif
}

void processSunflashQuery()
{
    const float threshold = 0.8;

    if (texture2D(diffuseMap, diffuseMapUV).a <= threshold)
        discard;
}

void main()
{
    vec4 color = vec4(0.0);

    if (pass == PASS_ATMOSPHERE)
        paintAtmosphere(color);
    else if (pass == PASS_ATMOSPHERE_NIGHT)
        paintAtmosphereNight(color);
    else if (pass == PASS_CLOUDS)
        paintClouds(color);
    else if (pass == PASS_MOON)
        paintMoon(color);
    else if (pass == PASS_SUN)
        paintSun(color);
    else if (pass == PASS_SUNGLARE)
        paintSunglare(color);
    else if (pass == PASS_SUNFLASH_QUERY)
    {
        processSunflashQuery();
        return;
    }

    color.rgb *= IGI_HEADROOM;   // IGI: headroom
    // IGI: noise before the 8-bit quantization of the sky (the sky's gradient
    // is stretched later by the eye adaptation, so steps become bands): a new
    // pattern every frame, so it averages out instead of standing as grain.
    // Colour noise counts with the alpha of the layer (blending), hence / a.
    vec2 igiFc = gl_FragCoord.xy + 5.588238 * mod(floor(osg_SimulationTime * 60.0), 64.0);
    vec3 d1 = fract(52.9829189 * fract(igiFc.xyx * vec3(0.06711056, 0.00583715, 0.02384186)
                                     + igiFc.yxy * vec3(0.00583715, 0.06711056, 0.04129341)));
    vec3 d2 = fract(52.9829189 * fract((igiFc.xyx + vec3(19.0, 47.0, 73.0)) * vec3(0.06711056, 0.00583715, 0.02384186)
                                     + (igiFc.yxy + vec3(31.0, 13.0, 59.0)) * vec3(0.00583715, 0.06711056, 0.04129341)));
    float skyDither = 4.0;  // amplitude in steps of the 8-bit frame
    vec3 igiDither = (d1 + d2 - 1.0) * skyDither / (255.0 * max(color.a, 0.25));
    color.rgb = max(color.rgb + igiDither, vec3(0.0));
    if (pass == PASS_CLOUDS || pass == PASS_ATMOSPHERE || pass == PASS_ATMOSPHERE_NIGHT)
        color.a = clamp(color.a + (d1.g + d2.b - 1.0) * (1.5 / 255.0), 0.0, 1.0);
    gl_FragData[0] = color;
}
