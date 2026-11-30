# Benchmarks na H200

A comparação principal usa os 14 atributos do perfil padrão e os mesmos IDs em todas as
avaliações. O recorte começa com 2.000 registros estratificados. Você pode usar o teste inteiro
com `MAX_SAMPLES=0`. Mantenha os modelos de uma comparação no mesmo recorte.

## Preparação no servidor

Construa uma imagem nova, com um nome separado da imagem anterior. Escolha uma GPU livre com
`uso_das_gpus`. Use o volume de dados para os resultados e para os caches. O diretório interno do
Docker continua no disco local. A imagem inclui ambientes Python separados para Kev e Laya.

```bash
cd ~/ollaya-ids
df -h / /home4/vequincozes
uso_das_gpus

export IMAGE_NAME=ollaya-ids:h200-benchmark
bash scripts/h200/build_image.sh

GPU=3    # troque pela GPU livre
export CONTAINER_NAME="ollaya-bench-$GPU"
export IDS_CACHE_DIR=/home4/vequincozes/cache/ollaya-ids
export IDS_OLLAYA_DIR=/home4/vequincozes/cache/ollaya
bash scripts/h200/start_container.sh "$GPU" /home4/vequincozes/resultados
docker exec "$CONTAINER_NAME" bash scripts/h200/verify_environment.sh
docker exec "$CONTAINER_NAME" /opt/laya-venv/bin/laya-train --help
```

Se os pesos já estiverem nos caches antigos, mudar os mounts vai criar caches vazios no
primeiro uso. A cópia dos arquivos existentes para as novas pastas é opcional. Evite benchmark
com outro processo usando a mesma GPU. O limite padrão é de oito threads de CPU. Use `THREADS`
para definir outro limite e mantenha-o igual entre avaliações comparáveis.

## Primeiro, uma rodada curta

Entre no container. Os comandos abaixo rodam em sequência. Para uma rodada longa, use
`docker exec -d` com redirecionamento de saída para `/resultados`, como no guia principal.

```bash
docker exec -it "$CONTAINER_NAME" bash
cd /workspace

export EVAL_SPLIT=validation MAX_SAMPLES=45 TRAIN_FRACTION=0.01
bash scripts/h200/benchmark.sh piloto tabular
bash scripts/h200/benchmark.sh piloto ollaya kev:0.8b
bash scripts/h200/benchmark.sh piloto laya

LAYA_EPOCHS=1 bash scripts/h200/benchmark.sh piloto train-laya
PILOTO=/resultados/ollaya-ids/benchmarks/piloto
bash scripts/h200/benchmark.sh piloto laya "$PILOTO/checkpoints/laya-ajustado"
bash scripts/h200/benchmark.sh piloto compare
```

O piloto verifica o caminho completo com poucos dados. As conclusões sobre desempenho devem
usar a série de validação e teste abaixo. Confira se os JSONs de recursos estão completos, se o
dispositivo real confere com o solicitado e se há avisos de truncamento nos servidores. Um
checkpoint parcial ou uma etapa que falhou pede uma série nova para a nova tentativa de treino.

## Sequência de experimentos

Ajuste receitas, texto e limiares na validação. Use o mesmo identificador de série no teste para
reusar os modelos tabulares treinados e os checkpoints escolhidos. Use outro identificador se
mudar a fração de treino, versão do modelo, perfil de atributos ou configuração de hardware.
Para comparar 1%, 10% e 100% do treino, use três séries e mantenha o recorte de avaliação.

```bash
export EVAL_SPLIT=validation MAX_SAMPLES=2000 TRAIN_FRACTION=1
SERIE=ereno-v1
BENCH=/resultados/ollaya-ids/benchmarks/$SERIE

bash scripts/h200/benchmark.sh "$SERIE" tabular
bash scripts/h200/benchmark.sh "$SERIE" ollaya kev:4b
bash scripts/h200/benchmark.sh "$SERIE" ollaya kev:0.8b
bash scripts/h200/benchmark.sh "$SERIE" ollaya laya:typed-decisions
DEVICE=cpu bash scripts/h200/benchmark.sh "$SERIE" laya
bash scripts/h200/benchmark.sh "$SERIE" laya
bash scripts/h200/benchmark.sh "$SERIE" train-laya
bash scripts/h200/benchmark.sh "$SERIE" laya "$BENCH/checkpoints/laya-ajustado"

# Kev original e ajustado pelo mesmo backend, precisão e política de cache.
KEV_AJUSTADO=/resultados/ollaya-ids/runs/SEU-CHECKPOINT-KEV
bash scripts/h200/benchmark.sh "$SERIE" kev jaredpalmer/kev-4b@v1.0
bash scripts/h200/benchmark.sh "$SERIE" kev "$KEV_AJUSTADO"
bash scripts/h200/benchmark.sh "$SERIE" compare
```

Também é possível gerar checkpoints com `train-kev 4b` ou `train-kev 0.8b` nessa série.
Avalie-os com `kev "$BENCH/checkpoints/kev-4b-ajustado"` ou o caminho do 0.8B. Se você
usar um checkpoint Kev antigo, a inferência terá telemetria, mas o perfil de recursos do treino
anterior só existe se ele tiver sido feito pelo coletor.

O Laya nativo usa o snapshot público `typed-decisions` registrado em `laya-base.txt` para o
original e para o início do ajuste. Para repetir o snapshot em outra série, passe
`LAYA_REVISION` com o SHA exibido nesse caminho. O ajuste usa a implementação oficial com
`soft-ce` e a calibração interna do Laya com uma fatia do treino. O relatório do treinador
registra quantos exemplos ficaram para calibração. A medição via Ollaya é uma configuração de
implantação separada e mantém registrados o tag e os detalhes do modelo efetivamente carregado.

### Efeito do texto

Use os dois checkpoints do Kev com as mesmas quatro combinações, sem treinar novamente. As
descrições excluídas deixam os mesmos nomes de classe e na mesma ordem. Esse teste mede
sensibilidade durante a inferência.

```bash
for config in jaredpalmer/kev-4b@v1.0 "$KEV_AJUSTADO"; do
    for instruction in original short; do
        for descriptions in full none; do
            if [[ "$instruction/$descriptions" == original/full ]]; then continue; fi
            INSTRUCTION="$instruction" DESCRIPTIONS="$descriptions" \
                bash scripts/h200/benchmark.sh "$SERIE" kev "$config"
        done
    done
done
bash scripts/h200/benchmark.sh "$SERIE" compare
```

Depois de escolher a configuração, repita somente as avaliações selecionadas com
`EVAL_SPLIT=test` e o mesmo identificador. Por exemplo:

```bash
export EVAL_SPLIT=test
bash scripts/h200/benchmark.sh "$SERIE" tabular
bash scripts/h200/benchmark.sh "$SERIE" kev jaredpalmer/kev-4b@v1.0
bash scripts/h200/benchmark.sh "$SERIE" kev "$KEV_AJUSTADO"
bash scripts/h200/benchmark.sh "$SERIE" laya
bash scripts/h200/benchmark.sh "$SERIE" laya "$BENCH/checkpoints/laya-ajustado"
TARGET_FPR=0.05 bash scripts/h200/benchmark.sh "$SERIE" compare
```

`TARGET_FPR` escolhe em cada modelo um limiar que atinja a taxa definida **na validação**.
O relatório mostra os falsos positivos e negativos **observados no teste** com esse limiar,
além das métricas pela classe mais provável. Selecione a meta antes de abrir os resultados de
teste. A comparação valida se todos os arquivos do mesmo relatório usaram os mesmos registros,
atributos e dados de origem.

## Como ler as medições

Os arquivos ficam em `/resultados/ollaya-ids/benchmarks/<série>`.

- `metrics.json`, `predictions.csv`, `per_class.csv` e `comparison.csv` mantêm as métricas
  preditivas. `latency.csv` guarda cada chamada, com p50, p95 e p99 no JSON.
- `infer/samples.csv` e `infer/resources.json` guardam as amostras de CPU, RAM, GPU, VRAM e
  potência. Os arquivos de treino ficam em `train/` para os modelos tabulares ou em
  `training/<modelo>/telemetry/` para os treinadores externos. O CSV é gravado durante a
  execução e continua disponível se o processo for interrompido. A falta do JSON final indica
  que não houve fechamento da fase.
- `server.json` e os logs registram o modelo e os detalhes que o servidor expõe. Os pesos do
  Kev ajustado são adaptadores sobre um modelo-base. O tamanho desse checkpoint isolado não
  representa o espaço total necessário para servir o modelo.
- O tempo de inicialização da API vai até o primeiro health check bem-sucedido. Para
  servidores que carregam sob demanda, o tempo da primeira chamada de aquecimento é
  reportado separadamente. Nos modelos tabulares, o tempo de carga é medido na leitura
  do arquivo salvo, durante a avaliação de teste.

A inferência é sequencial, uma observação por chamada, com aquecimento usando registros fora
do recorte avaliado. O tempo dos modelos locais inclui o pré-processamento. O tempo de APIs
inclui a ida e volta HTTP. Registre esses caminhos ao interpretar diferenças. O tempo das fases
externas de treino inclui a inicialização do processo e o salvamento do checkpoint. Downloads
eventuais também ocupam tempo, então compare novas medições com os caches já provisionados.

A RAM reportada é o pico **amostrado** da soma de RSS da árvore de processos, que pode contar
páginas compartilhadas mais de uma vez. A CPU usa tempo de usuário mais sistema. O wrapper
externo usa a contabilidade POSIX dos filhos aguardados quando disponível. Nas fases internas
a estimativa vem das amostras da árvore de processos; filhos muito curtos podem escapar.

A GPU é medida pela NVML na placa selecionada por UUID. A energia em joules é a diferença
entre leituras do contador cumulativo da **placa inteira**. O pico de VRAM é amostrado e inclui
a memória do modelo já carregado. A energia de CPU vem de contadores RAPL de **pacote inteiro**,
quando acessíveis. Em um host compartilhado, esse valor inclui outras cargas e não mede
a energia total do experimento. Métricas indisponíveis ficam vazias. O comando `watch nvidia-smi`
continua útil para acompanhar ao vivo, mas a fonte do relatório é o CSV produzido pelo coletor.

Referências de medição: [NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html),
[Linux powercap](https://kernel.org/doc/html/latest/power/powercap/powercap.html) e
[Metodologia do Ollaya Bench](https://bench.ollaya.dev/methodology).
