import { app } from "../../scripts/app.js";


app.registerExtension({ 
    name: "hjh.nodes",
    async setup() { 
        // alert("Setup complete!")
    },
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeType.comfyClass=="PastePILs") { 
            const onConnectionsChange = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function (side,slot,connect,link_info,output) {
                const r = onConnectionsChange?.apply(this, arguments);
                const lastInput = this.inputs[this.inputs.length-1];

                let empties = 0;
                for (let i = 0; i < this.inputs.length; i++) {
                    if(this.inputs[i].link === null){
                        empties ++
                    }
                }
                if(empties===0){
                    this.addInput(`${lastInput.name.replace(/\d+$/, '')}${slot+2}`, lastInput.type)
                }
                return r;
            }
        }
        if (nodeType.comfyClass=="AnyToJson") {
            const onConnectionsChange = nodeType.prototype.onConnectionsChange;
            console.log(nodeType)
            console.log(nodeData)
            console.log(app)
            nodeType.prototype.onConnectionsChange = function (side, slot, connect, link_info, output) {
                console.log("tttttttttttttt");
                console.log(side);
                console.log(slot);
                console.log(connect);
                console.log(link_info);
                console.log(output);
                const r = onConnectionsChange?.apply(this, arguments);
                console.log(this);
                console.log(this.inputs);
                const firstInput = this.inputs[0];
                const lastInput = this.inputs[this.inputs.length-1];
                const lastWidget = this.widgets[this.widgets.length-1];
                const widgetsValues = this.widgets_values;
                console.log(lastWidget);

                let empties = 0;
                let anyTypeCount = 0;
                for (let i = 0; i < this.inputs.length; i++) {
                    if(this.inputs[i].link === null) {
                        empties++
                    }
                    if(this.inputs[i].type === "*") {
                        anyTypeCount++;
                    }
                }
                console.log("empties" + empties);
                console.log(lastInput);
                if(empties === 1) {
                    console.log("addInput");
                    this.addInput(`${firstInput.name.replace(/\d+$/, '')}${anyTypeCount+1}`, firstInput.type)
                    //this.addWidget(lastWidget.type, `${lastWidget.name.replace(/\d+$/, '')}${slot+2}`, '')
                }
                if(empties === 1 && this.widgets.length < this.inputs.length) {
                    //this.addWidget(lastWidget.type, `${lastWidget.name.replace(/\d+$/, '')}${slot+2}`, '')
                }
                return r;
            }
        }
    }
})