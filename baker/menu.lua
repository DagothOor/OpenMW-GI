-- InteriorGI: settings menu renderer.
-- 'igiList': all choices as a vertical list, the current one marked; one
-- click selects (instead of the built-in 'select', which pages through the
-- choices with arrows and gets as wide as the longest name).
local core = require('openmw.core')
local ui = require('openmw.ui')
local async = require('openmw.async')
local util = require('openmw.util')
local I = require('openmw.interfaces')

local NORMAL = util.color.rgb(0.79, 0.65, 0.40)
local ACTIVE = util.color.rgb(1.0, 0.95, 0.75)

I.Settings.registerRenderer('igiList', function(value, set, argument)
    local l10n = core.l10n(argument.l10n)
    local rows = {}
    for _, item in ipairs(argument.items) do
        local on = item == value
        table.insert(rows, {
            template = I.MWUI.templates.textNormal,
            props = {
                text = (on and '> ' or '   ') .. l10n(item),
                textColor = on and ACTIVE or NORMAL,
            },
            events = {
                mouseClick = async:callback(function()
                    set(item)
                end),
            },
        })
    end
    return {
        template = I.MWUI.templates.box,
        content = ui.content {
            {
                template = I.MWUI.templates.padding,
                content = ui.content {
                    {
                        type = ui.TYPE.Flex,
                        props = { horizontal = false },
                        content = ui.content(rows),
                    },
                },
            },
        },
    }
end)

return {}
