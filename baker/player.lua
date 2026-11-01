-- InteriorGI: switch the baked lighting shader when the player changes cell,
-- and tell the shader where the flickering lights are.
local self = require('openmw.self')
local nearby = require('openmw.nearby')
local types = require('openmw.types')
local util = require('openmw.util')
local postprocessing = require('openmw.postprocessing')
local storage = require('openmw.storage')
local async = require('openmw.async')
local I = require('openmw.interfaces')
local cells = require('scripts.interiorgi.cells')
local flickerTypes = require('scripts.interiorgi.flicker')
-- baked exterior regions: { shader, x0, y0, x1, y1 } (may be missing)
local okExt, exteriors = pcall(require, 'scripts.interiorgi.exteriors')
if not okExt then
    exteriors = {}
end

-- user settings
local EXPOSURE_EV = 0.0      -- fixed exposure of the baked lighting in EV (linear light)
local EYE_ADAPTATION = true  -- exposure follows the brightness of the view (igi_exposure)
local FLICKER = 1.0          -- flame flicker amplitude (0 = steady, 2 = twice as strong)

local FLICKER_SHADER = nil  -- 'igi_flicker': flame flicker where nothing is baked (not finished)
local MAX_LIGHTS = 64                  -- size of uFlick in the shaders
local RESCAN = 1.0                     -- seconds between scans of lamps in the scene
local HAND_HEIGHT = 100                -- carried torch: game units above the feet

local EXPOSURE_SHADER = 'igi_exposure'
local EXT_DEFAULT = 'igi_ext_sky'

-- in-game settings (Options, Scripts, InteriorGI)
I.Settings.registerPage {
    key = 'InteriorGI',
    l10n = 'InteriorGI',
    name = 'pageName',
    description = 'pageDescription',
}
I.Settings.registerGroup {
    key = 'SettingsInteriorGI',
    page = 'InteriorGI',
    l10n = 'InteriorGI',
    name = 'groupName',
    permanentStorage = true,
    settings = {
        { key = 'ambient', renderer = 'number', default = 0.5, name = 'ambientName',
          description = 'ambientDescription', argument = { min = 0.0, max = 2.0 } },
        { key = 'contactLamps', renderer = 'number', default = 32, name = 'contactLampsName',
          description = 'contactLampsDescription', argument = { min = 0, max = 256, integer = true } },
        { key = 'contactSun', renderer = 'number', default = 64, name = 'contactSunName',
          description = 'contactSunDescription', argument = { min = 0, max = 512, integer = true } },
        { key = 'shadowDistance', renderer = 'number', default = 2048, name = 'shadowDistanceName',
          description = 'shadowDistanceDescription', argument = { min = 512, max = 32768, integer = true } },
        { key = 'horizon', renderer = 'number', default = 1, name = 'horizonName',
          description = 'horizonDescription', argument = { min = 0, max = 3, integer = true } },
        { key = 'debugView', renderer = 'number', default = 0, name = 'debugViewName',
          description = 'debugViewDescription', argument = { min = 0, max = 10, integer = true } },
    },
}
local settings = storage.playerSection('SettingsInteriorGI')

local current = nil
local exposure = nil
local currentKey = false
local staticLights = {}  -- { pos, code } of flickering lamps in the scene
local rescanTimer = 0

local function cellKey(cell)
    if cell == nil then
        return nil
    end
    if cell.isExterior then
        local p = self.position
        for _, r in ipairs(exteriors) do
            if p.x >= r[2] and p.y >= r[3] and p.x <= r[4] and p.y <= r[5] then
                return 'ext:' .. r[1]
            end
        end
        return 'ext:' .. EXT_DEFAULT  -- no probes here: open sky model
    end
    return string.lower(cell.name or cell.id or '')
end

-- stable per-object number 0..996, so every lamp flickers its own way
local function seedOf(obj)
    local s = 0
    local id = tostring(obj.id)
    for i = 1, #id do
        s = (s * 31 + string.byte(id, i)) % 997
    end
    return s
end

local function typeOfLight(obj)
    local rec = types.Light.record(obj)
    if rec == nil then
        return nil
    end
    return flickerTypes[string.lower(tostring(rec.id))]
end

local function scanStatic()
    staticLights = {}
    for _, obj in ipairs(nearby.items) do
        if types.Light.objectIsInstance(obj) then
            local t = typeOfLight(obj)
            if t then
                table.insert(staticLights, { pos = obj.position, code = t * 1000 + seedOf(obj) })
            end
        end
    end
end

local function collect()
    local list = {}
    for _, l in ipairs(staticLights) do
        table.insert(list, l)
    end
    local slot = types.Actor.EQUIPMENT_SLOT.CarriedLeft
    for _, actor in ipairs(nearby.actors) do
        local ok, item = pcall(types.Actor.getEquipment, actor, slot)
        if ok and item and types.Light.objectIsInstance(item) then
            local t = typeOfLight(item)
            if t then
                table.insert(list, {
                    pos = actor.position + util.vector3(0, 0, HAND_HEIGHT),
                    code = t * 1000 + seedOf(actor),
                })
            end
        end
    end
    -- nearest first, the shader takes at most MAX_LIGHTS
    local p = self.position
    table.sort(list, function(a, b) return (a.pos - p):length2() < (b.pos - p):length2() end)
    local arr = {}
    for i = 1, MAX_LIGHTS do
        local l = list[i]
        if l then
            arr[i] = util.vector4(l.pos.x, l.pos.y, l.pos.z, l.code)
        else
            arr[i] = util.vector4(0, 0, 0, 0)
        end
    end
    return arr
end

-- eye adaptation stays on everywhere, after the baked lighting
local function ensureExposure()
    if not EYE_ADAPTATION or exposure ~= nil then
        return
    end
    local ok, shader = pcall(postprocessing.load, EXPOSURE_SHADER)
    if not ok or shader == nil then
        exposure = false
        print('InteriorGI: cannot load ' .. EXPOSURE_SHADER .. ': ' .. tostring(shader))
        return
    end
    if not shader:isEnabled() then
        shader:enable(0)
    end
    exposure = shader
end

-- the settings into the active shader
local function applySettings()
    if current == nil then
        return
    end
    if string.sub(currentKey or '', 1, 4) == 'ext:' then
        pcall(current.setFloat, current, 'uContactLength', settings:get('contactSun') or 64)
        pcall(current.setFloat, current, 'uContactThickness', 12)
        pcall(current.setFloat, current, 'uHorizonShadows', settings:get('horizon') or 1)
        pcall(current.setFloat, current, 'uShadowDistance', settings:get('shadowDistance') or 2048)
        pcall(current.setFloat, current, 'uContactLamps', settings:get('contactLamps') or 32)
        pcall(current.setFloat, current, 'uDebug', settings:get('debugView') or 0)
    else
        pcall(current.setFloat, current, 'uAmbient', settings:get('ambient') or 0.5)
        pcall(current.setFloat, current, 'uContactLength', settings:get('contactLamps') or 32)
        pcall(current.setFloat, current, 'uContactThickness', 12)
        pcall(current.setFloat, current, 'uDebug', settings:get('debugView') or 0)
    end
end
settings:subscribe(async:callback(function() applySettings() end))

local function switchTo(key)
    if current ~= nil then
        current:disable()
        current = nil
    end
    if key == nil then
        return
    end
    local shaderName = cells[key] or FLICKER_SHADER
    local isExt = string.sub(key, 1, 4) == 'ext:'
    if isExt then
        shaderName = string.sub(key, 5)
    end
    if shaderName == nil then
        return
    end
    local okLoad, shader = pcall(postprocessing.load, shaderName)
    if (not okLoad or shader == nil) and isExt and shaderName ~= EXT_DEFAULT then
        -- region listed but its shader is missing: the open sky model
        print('InteriorGI: cannot load ' .. tostring(shaderName) .. ', using ' .. EXT_DEFAULT)
        shaderName = EXT_DEFAULT
        okLoad, shader = pcall(postprocessing.load, shaderName)
    end
    if not okLoad or shader == nil then
        print('InteriorGI: cannot load ' .. tostring(shaderName) .. ': ' .. tostring(shader))
        return
    end
    shader:enable(0)   -- first in the chain, before eye adaptation, tone mapping or bloom
    if isExt then
        current = shader
        applySettings()
        return
    end
    if cells[key] then
        shader:setFloat('uExposure', EXPOSURE_EV)
    end
    shader:setFloat('uFlicker', FLICKER)
    current = shader
    applySettings()
end

return {
    engineHandlers = {
        onUpdate = function(dt)
            ensureExposure()
            local key = cellKey(self.cell)
            if key ~= currentKey then
                currentKey = key
                switchTo(key)
                rescanTimer = 0
            end
            if current == nil then
                return
            end
            rescanTimer = rescanTimer - dt
            if rescanTimer <= 0 then
                rescanTimer = RESCAN
                scanStatic()
            end
            if string.sub(currentKey or '', 1, 4) ~= 'ext:' then
                pcall(current.setVector4Array, current, 'uFlick', collect())
            end
        end,
        onLoad = function()
            currentKey = false
        end,
    },
}
