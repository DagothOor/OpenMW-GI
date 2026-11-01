#version 120
// IGI: 1 = sun shadow only through the InteriorGI post shaders (see main),
// 0 = the engine draws it as usual
#define IGI_SUN_SHADOW_IN_POST 1

// IGI: terrain passes its own specular data to specMapToPBR
#define IGI_TERRAIN 1
// IGI: land vertex colours keep only their tint, not their painted darkness
#define IGI_TERRAIN_VC_HUE_ONLY 1
// IGI: height based blending of terrain textures (needs _nh maps with height
// in alpha); strength: how far the height may shift the transition
// (1 = by up to +-0.5 of the blend in the middle of a transition)
#define IGI_HEIGHT_BLEND 1
#define IGI_HEIGHT_BLEND_STRENGTH 0.6

#if @useUBO
    #extension GL_ARB_uniform_buffer_object : require
#endif

#if @useGPUShader4
    #extension GL_EXT_gpu_shader4: require
#endif

varying vec2 uv;

uniform sampler2D diffuseMap;

#if @normalMap
uniform sampler2D normalMap;
#endif

#if @blendMap
uniform sampler2D blendMap;
#endif

varying float euclideanDepth;
varying float linearDepth;

#define PER_PIXEL_LIGHTING (@normalMap || @specularMap || @forcePPL)

#if !PER_PIXEL_LIGHTING
centroid varying vec3 passLighting;
centroid varying vec3 passSpecular;
centroid varying vec3 shadowDiffuseLighting;
centroid varying vec3 shadowSpecularLighting;
#endif
varying vec3 passViewPos;
varying vec3 passNormal;

uniform vec2 screenRes;
uniform float far;

#include "vertexcolors.glsl"
#include "shadows_fragment.glsl"
#include "lib/light/lighting.glsl"
#include "lib/light/lighting_pbr.glsl"
#include "lib/material/parallax.glsl"
#include "fog.glsl"
#include "compatibility/normals.glsl"

void main()
{
    vec2 adjustedUV = (gl_TextureMatrix[0] * vec4(uv, 0.0, 1.0)).xy;

#if @parallax
    float height = texture2D(normalMap, adjustedUV).a;
    adjustedUV += getParallaxOffset(transpose(normalToViewMatrix) * normalize(-passViewPos), height);
#endif
    vec4 diffuseTex = texture2D(diffuseMap, adjustedUV);
    gl_FragData[0] = vec4(diffuseTex.xyz, 1.0);

    vec4 diffuseColor = getDiffuseColor();
    vec3 igiTerrainAmbient = getAmbientColor().xyz;
#if IGI_TERRAIN_VC_HUE_ONLY
    // IGI: the land's vertex colours are hand painted: tint of the region and
    // dark patches as shadows under houses, rocks and trees.  The shadows now
    // come from the lighting (engine, probes, horizon maps), so the painted
    // darkness is removed and only the tint is kept: the colour is divided by
    // its brightness.  Very dark colours carry no reliable tint (fade to grey).
    {
        float igiY = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
        vec3 igiHue = min(diffuseColor.rgb / max(igiY, 1e-3), vec3(1.5));
        diffuseColor.rgb = mix(vec3(1.0), igiHue, smoothstep(0.03, 0.15, igiY));
        igiTerrainAmbient = diffuseColor.rgb;
    }
#endif
    gl_FragData[0].a *= diffuseColor.a;

#if @blendMap
    vec2 blendMapUV = (gl_TextureMatrix[1] * vec4(uv, 0.0, 1.0)).xy;
    float blend = texture2D(blendMap, blendMapUV).a;
#if @parallax && IGI_HEIGHT_BLEND
    // IGI: height based blending.  Terrain is drawn layer by layer, each
    // layer over the ones before it with the blend map as transparency.
    // The height of the layer (alpha of its _nh map) shifts its transparency
    // up on its high parts (stones, clumps) and down in its hollows, so the
    // layer comes through on the raised parts first.  The shift is largest
    // in the middle of the transition (blend 0.5) and vanishes where the
    // layer is fully absent or fully present (factor 4 b (1 - b)), so the
    // original soft transition stays and only gains the relief.
    // Fade out height shift in the distance so multi-pass alpha blending of
    // terrain layers does not corrupt the encoded normal length in gl_FragData[1]
    // and show height-blend blotches through dense fog.
    float igiFogFade = clamp((gl_Fog.end - euclideanDepth) * gl_Fog.scale, 0.0, 1.0);
    blend = clamp(blend + (height - 0.5) * IGI_HEIGHT_BLEND_STRENGTH * igiFogFade * 4.0 * blend * (1.0 - blend), 0.0, 1.0);
#endif
    gl_FragData[0].a *= blend;
#endif

#if @normalMap
    vec4 normalTex = texture2D(normalMap, adjustedUV);
    vec3 normal = normalTex.xyz * 2.0 - 1.0;
#if @reconstructNormalZ
    normal.z = sqrt(1.0 - dot(normal.xy, normal.xy));
#endif
    vec3 viewNormal = normalToView(normal);
#else
    vec3 viewNormal = normalize(gl_NormalMatrix * passNormal);
#endif

    float shadowing = unshadowedLightRatio(linearDepth);
    // IGI: the sun shadow is applied by the InteriorGI post shaders
    // (softened, or from the baked horizon maps): the colour is lit without
    // it, the shadow goes to the post shaders in the length of the normal.
    // The engine's hard shadow edge would otherwise stay in the picture.
    float igiShadow = shadowing;
#ifdef IGI_PHYSICAL_FALLOFF
    // Sun highlight: shadowed by the engine's shadow map only.  Beyond the
    // map (0.8 .. 0.9 of its distance, the same band where the post shaders
    // hand the sun shadow over to the horizon maps) the post shaders shadow
    // the sunlight with data the engine does not have; they can only scale
    // the whole colour, so a highlight drawn here would stay in their
    // shadows as a pale glare.  It is faded out there instead.
    float igiSpecFar = 1.0;
#if SHADOWS
    igiSpecFar = 1.0 - smoothstep(0.8 * maximumShadowMapDistance, 0.9 * maximumShadowMapDistance, length(passViewPos));
#endif
    igiSpecShadow = igiShadow * igiSpecFar;
#endif
#if IGI_SUN_SHADOW_IN_POST
    shadowing = 1.0;
#endif
    
#if PBR_BYPASS
    
    vec3 lighting, specular;
#if !PER_PIXEL_LIGHTING
    lighting = passLighting + shadowDiffuseLighting * shadowing;
    specular = passSpecular + shadowSpecularLighting * shadowing;
#else
#if @specularMap
    float shininess = 128.0; // TODO: make configurable
    vec3 specularColor = vec3(diffuseTex.a);
#else
    float shininess = gl_FrontMaterial.shininess;
    vec3 specularColor = getSpecularColor().xyz;
#endif
    vec3 diffuseLight, ambientLight, specularLight;
    doLighting(passViewPos, viewNormal, shininess, shadowing, diffuseLight, ambientLight, specularLight);
    lighting = diffuseColor.xyz * diffuseLight + getAmbientColor().xyz * ambientLight + getEmissionColor().xyz;
    specular = specularColor * specularLight;
#endif

    clampLightingResult(lighting);
    gl_FragData[0].xyz = gl_FragData[0].xyz * lighting + specular;

#else // PBR_BYPASS

    vec3 color = gl_FragData[0].xyz;
    float metallicity = 0.0;
    float roughness = 1.0;
    float ao = 1.0;
    float f0 = 0.04;
#if @specularMap
    vec4 specTex = vec4(0.0, diffuseTex.a, 1.0, 1.0);
    specMapToPBR(specTex, metallicity, roughness, ao, f0);
#else
    fakePbrEstimate(color, metallicity, roughness, ao, f0);
#endif
    //roughness = mix(roughness, 0.0, gl_FrontMaterial.shininess);

    float a = 1.0;
    gl_FragData[0].xyz = doLightingPBR(a, gl_FragData[0].xyz, diffuseColor.xyz, igiTerrainAmbient, getEmissionColor().xyz, getSpecularColor().xyz, passViewPos, viewNormal, shadowing, metallicity, roughness, ao, f0);

#endif // PBR_BYPASS

    gl_FragData[0] = applyFogAtDist(gl_FragData[0], euclideanDepth, linearDepth, far);

#if !@disableNormals && @writeNormals
    // IGI: the length of the normal carries the sun shadow for the InteriorGI
    // post shaders: |n| = 0.5 + 0.5 * shadowing (1 = lit)
    gl_FragData[1].xyz = viewNormal * (0.25 + 0.25 * clamp(igiShadow, 0.0, 1.0)) + 0.5;
#endif

    applyShadowDebugOverlay();
}
